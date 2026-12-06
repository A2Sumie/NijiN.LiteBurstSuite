#pragma once
#include "nj_native_colour.hpp"

namespace nj_rigid {
// Point sampled data admit a common translation when multiple independent image regions
// predict its two components. Fit on alternate sites, compare against the dense field on held sites.
inline nj_col::P point_guide(const float* raw,int h,int w,const uint8_t (&cf)[6][6],const std::array<float,3>& wb){
    const int H=h/2,W=w/2;nj_col::P guide(size_t(H)*W);
    for(int y=0;y<H;y++)for(int x=0;x<W;x++){
        double v=0;for(int j=0;j<2;j++)for(int k=0;k<2;k++)v+=raw[size_t(y*2+j)*w+x*2+k]*wb[cf[(2*y+j)%6][(2*x+k)%6]];
        guide[size_t(y)*W+x]=float(.25*v);
    }
    return guide;
}
inline bool confirm(const float* a,const float* b,int H,int W,nj_col::P& fy,nj_col::P& fx,bool wide=false) {
    using namespace nj_col;
    if(!a||!b||H<40||W<40||fy.size()!=size_t(H)*W||fx.size()!=fy.size())return false;
    struct View { int sy,sx,h,w;P a,b,gx,gy;double mag,xx,yy,xy;Shift d;};
    std::vector<View> views, parallax_views;std::vector<double> dx,dy;
    for(int ty=0;ty<3;ty++)for(int tx=0;tx<3;tx++){
        int h=std::min(80,H/3),w=std::min(80,W/3),sy=std::clamp((2*ty+1)*H/6-h/2,0,H-h),sx=std::clamp((2*tx+1)*W/6-w/2,0,W-w);
        if(h<16||w<16)continue;
        P av(size_t(h)*w),bv(av.size());
        double mu=0;for(int y=0;y<h;y++)for(int x=0;x<w;x++){int i=y*w+x,j=(y+sy)*W+x+sx;av[i]=a[j];bv[i]=b[j];mu+=std::abs(a[j]);}
        mu=std::max(1e-12,mu/av.size());
        View v{sy,sx,h,w,smooth(av,h,w,wide?1.15:1.75),smooth(bv,h,w,wide?1.15:1.75),{},{},mu,0,0,0,{}};
        gradients(v.b,h,w,v.gx,v.gy);
        for(int it=0;it<10;it++){
            double xx=0,xy=0,yy=0,ex=0,ey=0;unsigned count=0;
            for(int y=5;y<h-5;y+=2)for(int x=5;x<w-5;x+=2){
                int i=y*w+x;double u=x+v.d[0],t=y+v.d[1];
                double er=v.a[i]-sample(v.b,h,w,u,t),gx=bil(v.gx,h,w,u,t),gy=bil(v.gy,h,w,u,t);
                double ww=1/std::hypot(1.,er/(.012*mu));++count;
                xx+=ww*gx*gx;yy+=ww*gy*gy;xy+=ww*gx*gy;ex+=ww*gx*er;ey+=ww*gy*er;
            }
            if(!count)break;
            v.xx=xx/count;v.yy=yy/count;v.xy=xy/count;
            if(!step(xx,xy,yy,ex,ey,v.d))break;
        }
        const double tr=v.xx+v.yy,lam=.5*(tr-std::hypot(v.xx-v.yy,2*v.xy));
        if(lam>4e-7*mu*mu && lam>.012*tr){
            if(std::hypot(v.d[0],v.d[1])<3.5){dx.push_back(v.d[0]);dy.push_back(v.d[1]);views.push_back(std::move(v));}
            else parallax_views.push_back(std::move(v));
        }
    }
    if(views.size()<4)return false;
    auto median=[](std::vector<double> d){std::sort(d.begin(),d.end());return .5*(d[(d.size()-1)/2]+d[d.size()/2]);};
    double mx=median(dx),my=median(dy);int agree=0;double wx=0,wy=0,sw=0;
    for(const auto& v:views) {
        const double dist=std::hypot(v.d[0]-mx,v.d[1]-my);if(dist>.16)continue;
        const double wt=std::sqrt(v.xx*v.yy-v.xy*v.xy)/(1+dist*dist*100);
        ++agree;sw+=wt;wx+=wt*v.d[0];wy+=wt*v.d[1];
    }
    if(agree<4||agree*4<int(views.size())*3||!(sw>0))return false;
    mx=wx/sw;my=wy/sw;double eo=0,en=0,e0=0;int better=0;
    auto eval_view_parallax=[&](const View& v,double& ov_m,double& nv_m,double& zv_m)->bool{
        double ov=0,nv=0,zv=0;int n=0;
        for(int y=6;y<v.h-5;y+=2)for(int x=6;x<v.w-5;x+=2){
            int i=y*v.w+x,j=(y+v.sy)*W+v.sx+x;double ref=v.a[i],k=.025*v.mag;
            auto cost=[&](double z){double r=(ref-z)/k;return std::hypot(1.,r)-1;};
            ov+=cost(sample(v.b,v.h,v.w,x+std::clamp(double(fx[j]),-4.,4.),y+std::clamp(double(fy[j]),-4.,4.)));
            nv+=cost(sample(v.b,v.h,v.w,x+mx,y+my));zv+=cost(v.b[i]);++n;
        }
        if(!n){ov_m=nv_m=zv_m=0;return true;}
        ov_m=ov/n;nv_m=nv/n;zv_m=zv/n;
        return !(nv_m>1.25*ov_m+.02);
    };
    for(const auto& v:views){
        double ov_m=0,nv_m=0,zv_m=0;
        if(!eval_view_parallax(v,ov_m,nv_m,zv_m))return false;
        if(nv_m<=1.02*ov_m+1e-9)++better;
        eo+=ov_m;en+=nv_m;e0+=zv_m;
    }
    for(const auto& v:parallax_views){
        double ov_m=0,nv_m=0,zv_m=0;
        if(!eval_view_parallax(v,ov_m,nv_m,zv_m))return false;
    }
    if(!(en<(wide?1.04:.95)*eo && en<.80*e0 && better*4>=(wide?2:3)*int(views.size())))return false;
    std::fill(fx.begin(),fx.end(),float(mx));std::fill(fy.begin(),fy.end(),float(my));return true;
}

// Censored point-sampled bursts: use the unsaturated neighbouring measurements to
// correct the colour bleeding from a clipped channel. RGB values at sample sites are camera-linear.
inline void censored_points(float* rgb,int h,int w,const uint8_t (&cf)[6][6],const std::vector<nj_col::P>& raw,
                            const std::vector<nj_col::P>& fy,const std::vector<nj_col::P>& fx){
    using namespace nj_col;
    if(!rgb||h<16||w<16||raw.size()<4||raw.size()!=fy.size()||fx.size()!=fy.size())return;
    const int H=2*h,W=2*w,hh=h/2,ww=w/2,nf=std::min<int>(12,raw.size());
    for(size_t k=0;k<raw.size();k++)if(raw[k].size()!=size_t(h)*w||fx[k].size()!=size_t(hh)*ww||fy[k].size()!=fx[k].size())return;
    bool censor=false;for(float v:raw[0])if(v>=.975f){censor=true;break;}if(!censor)return;
    std::vector<float> previous;
    for(int iy=0;iy<H;iy+=128){
      int ybase=std::max(0,iy-36),ystop=std::min(H,iy+128+36);
      std::vector<float> source(rgb+3*size_t(ybase)*W,rgb+3*size_t(ystop)*W);
      if(!previous.empty())std::copy(previous.begin(),previous.end(),source.begin());
      int ynext=std::min(H,iy+128),ybnext=std::max(0,ynext-36);
      previous.assign(source.begin()+3*size_t(ybnext-ybase)*W,source.begin()+3*size_t(ynext-ybase)*W);
      for(int ix=0;ix<W;ix+=128){
        int ey=std::min(H,iy+128),ex=std::min(W,ix+128);
        // Only tiles with a physical saturation witness in or immediately around the core.
        bool clip=false;
        for(int r=std::max(0,iy/2-12);r<std::min(h,ey/2+12)&&!clip;r++)
            for(int c=std::max(0,ix/2-12);c<std::min(w,ex/2+12);c++)if(raw[0][size_t(r)*w+c]>=.975f){clip=true;break;}
        if(!clip)continue;
        // Snapshot a read halo large enough for the bounded local inverse map.
        int top=std::max(0,iy/2-16),left=std::max(0,ix/2-16),bottom=std::min(h,ey/2+16),right=std::min(w,ex/2+16);
        int sh=bottom-top,sw=right-left;size_t n=size_t(sh)*sw;
        RGB wr{P(n),P(n),P(n)},er{P(n),P(n),P(n)};int seen=0;
        for(int nfidx=0;nfidx<nf;nfidx++){
            int k=int(std::lround(double(nfidx)*(raw.size()-1)/(nf-1)));++seen;
            for(int y=top;y<bottom;y++)for(int x=left;x<right;x++){
                size_t pi=size_t(y)*w+x;double v=raw[k][pi];if(v<=0||v>=.965)continue;
                double sx=x,sy=y;
                for(int iter=0;iter<2;iter++){
                    double dx=2*bil(fx[k],hh,ww,sx*.5,sy*.5),dy=2*bil(fy[k],hh,ww,sx*.5,sy*.5);
                    sx=x-dx;sy=y-dy;
                }
                if(std::abs(sx-x)>8||std::abs(sy-y)>8||sx<left||sx>=right-1||sy<top||sy>=bottom-1)continue;
                int ch=cf[y%6][x%6],nx=int(sx),ny=int(sy),X=int(2*sx),Y=int(2*sy);
                double ax=2*sx-X,ay=2*sy-Y,old=0;
                for(int j=0;j<=1;j++)for(int i=0;i<=1;i++)
                    old+=(i?ax:1-ax)*(j?ay:1-ay)*source[3*(size_t(Y+j-ybase)*W+X+i)+ch];
                double res=v-old,px=sx-nx,py=sy-ny;
                for(int j=0;j<2;j++)for(int i=0;i<2;i++){
                    size_t u=size_t(ny+j-top)*sw+nx+i-left;double weight=(i?px:1-px)*(j?py:1-py);
                    er[ch][u]+=float(res*weight);wr[ch][u]+=float(weight);
                }
            }
        }
        for(int ch=0;ch<3;ch++){er[ch]=smooth(er[ch],sh,sw,.86);wr[ch]=smooth(wr[ch],sh,sw,.86);}
        double ch_dens[3]{0.,0.,0.};
        for(int r6=0;r6<6;++r6)for(int c6=0;c6<6;++c6)if(cf[r6][c6]<3u)ch_dens[cf[r6][c6]]+=1./36.;
        for(int ch=0;ch<3;++ch)if(!(ch_dens[ch]>0.))ch_dens[ch]=(ch==1?.5:.25);
        for(int y=iy;y<ey;y++)for(int x=ix;x<ex;x++){
            float* z=rgb+3*(size_t(y)*W+x);double bound=1;double d[3]{};
            for(int ch=0;ch<3;ch++){
                double weight=bil(wr[ch],sh,sw,.5*x-left,.5*y-top);
                bound=std::min(bound,ramp((weight/(seen*ch_dens[ch])-.37)/.39));
                d[ch]=bil(er[ch],sh,sw,.5*x-left,.5*y-top)/std::max(1e-9,weight);
            }
            const double mix=.95*bound*ramp((.965-std::max({z[0],z[1],z[2]}))/.08);
            for(int ch=0;ch<3;ch++)z[ch]+=float(mix*d[ch]);
        }
      }
    }
}
} // namespace nj_rigid
