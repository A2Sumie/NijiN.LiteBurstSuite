#pragma once
// Translated, near-neutral narrowband RAW: certify geometry before distributing aliased energy.
// CPU host code, shared by CPU/Metal/Vulkan. Physical native centers are (x+.5,y+.5).
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace nj_phase {
using Complex = std::complex<double>;
using XY = std::array<double, 2>;
using Burst = std::vector<std::vector<float>>;
constexpr double tau=6.28318530717958647692528677;
constexpr int modes=4, dim=1+4*modes;
using Vec=std::array<double,dim>;
using Matrix=std::array<Vec,dim>;
struct Plan {
    enum Status { generic, ambiguous, low_geometry, envelope_geometry, x_direction, y_direction };
    Status status=generic;
    int h=0,w=0, high=-1;
    double best=0, runner=0, raw_error=0, evidence_ratio=0;
    std::vector<XY> shifts, aliases;
    int selected=-1;
    int preview_index=-1;               // Native-band representative only; this is not a geometry certificate.
    Complex target{};                  // Native-aperture coefficient in selected continuous basis (2x child-box).
    Complex target_1x{};               // Native 1x pixel-box coefficient in native-band basis at (x+.5,y+.5).
    Complex preview{};
    Complex preview_1x{};
    uint8_t cfa[6][6]{};
    std::array<int,4> votes{};
    bool certified() const {return status==low_geometry || status==envelope_geometry;}
    bool directional() const {return status==x_direction || status==y_direction;}
};
struct Result { Plan plan; size_t centered_pixels=0, spectral_pixels=0; };

namespace detail {
inline double dot(XY a,XY b){return a[0]*b[0]+a[1]*b[1];}
inline double clamp(double v,double lo,double hi){return std::max(lo,std::min(hi,v));}
inline double length(XY a){return std::hypot(a[0],a[1]);}
inline Complex wave(double a){return {std::cos(a),std::sin(a)};}
inline double median(std::vector<double> v){
    if(v.empty())return 0;
    const auto n=v.size()/2;
    std::nth_element(v.begin(),v.begin()+static_cast<std::ptrdiff_t>(n),v.end());return v[n];
}
inline bool solve(Matrix a,Vec b,int n,Vec& out){
    double top=0;for(int j=0;j<n;++j)top=std::max(top,std::abs(a[j][j]));
    if(!(top>0))return false;
    for(int i=0;i<n;++i){
        int p=i;for(int j=i+1;j<n;++j)if(std::abs(a[j][i])>std::abs(a[p][i]))p=j;
        if(std::abs(a[p][i])<top*1e-11)return false;
        if(p!=i){std::swap(a[p],a[i]);std::swap(b[p],b[i]);}
        const double d=1/a[i][i];
        for(int j=i+1;j<n;++j){double q=a[j][i]*d;for(int k=i+1;k<n;++k)a[j][k]-=q*a[i][k];b[j]-=q*b[i];}
    }
    for(int i=n-1;i>=0;--i){double z=b[i];for(int j=i+1;j<n;++j)z-=a[i][j]*out[j];out[i]=z/a[i][i];}
    return true;
}
struct Normal {
    Matrix g{};Vec b{};
    void add(const Vec& row,double v,int n){
        for(int i=0;i<n;++i){b[i]+=row[i]*v;for(int j=0;j<=i;++j)g[i][j]+=row[i]*row[j];}
    }
    bool finish(int n,Vec& out){for(int i=0;i<n;++i)for(int j=i+1;j<n;++j)g[i][j]=g[j][i];return solve(g,b,n,out);}
};
inline int pow2(int n){int t=1;while(t<n)t*=2;return t;}
inline void fft(Complex* a,int n){
    for(int i=1,j=0;i<n;++i){int b=n>>1;for(;j&b;b>>=1)j^=b;j^=b;if(j>i)std::swap(a[i],a[j]);}
    for(int len=2;len<=n;len*=2){const Complex step=wave(-tau/len);for(int j=0;j<n;j+=len){
        Complex tw(1,0);for(int i=0;i<len/2;++i){Complex u=a[j+i],v=tw*a[j+i+len/2];a[j+i]=u+v;a[j+i+len/2]=u-v;tw*=step;}
    }}
}
inline std::vector<XY> detect(const std::vector<float>& a,int h,int w){
    // Bound spectral work per ROI independent of sensor resolution.
    const int hh=std::min(192,h-8),ww=std::min(192,w-8),hn=pow2(hh),wn=pow2(ww),y0=(h-hh)/2,x0=(w-ww)/2;
    const double sep=3.0/std::min(hh,ww);
    double avg=0;for(int y=0;y<hh;++y)for(int x=0;x<ww;++x)avg+=a[size_t(y+y0)*w+x+x0];avg/=double(hh)*ww;
    std::vector<Complex> spec(size_t(hn)*wn),line(static_cast<size_t>(hn));
    for(int y=0;y<hh;++y){const double wy=.5-.5*std::cos(tau*y/(hh-1));
        for(int x=0;x<ww;++x)spec[size_t(y)*wn+x]=(a[size_t(y+y0)*w+x+x0]-avg)*wy*(.5-.5*std::cos(tau*x/(ww-1)));
        fft(&spec[size_t(y)*wn],wn);}
    for(int x=0;x<wn;++x){for(int y=0;y<hn;++y)line[y]=spec[size_t(y)*wn+x];fft(line.data(),hn);
        for(int y=0;y<hn;++y)spec[size_t(y)*wn+x]=line[y];}
    struct Peak {double v;XY f;};std::vector<Peak> ps;
    for(int y=0;y<hn;++y)for(int x=0;x<=wn/2;++x){
        const XY f{double(x)/wn,double(y<=hn/2?y:y-hn)/hn};if(length(f)<std::max(.007,1.1/std::min(hh,ww)))continue;
        bool mx=true;double v=std::norm(spec[size_t(y)*wn+x]);
        for(int j=-2;j<=2 && mx;++j)for(int i=-2;i<=2;++i){
            if(std::norm(spec[size_t((y+j+hn)%hn)*wn+(x+i+wn)%wn])>v){mx=false;break;}}
        if(mx)ps.push_back({v,f});
    }
    std::sort(ps.begin(),ps.end(),[](const auto& a0,const auto& b){return a0.v>b.v;});
    std::vector<XY> fs;for(const auto& p:ps){if(p.v<ps.front().v*.0025)break;bool ok=true;
        for(const auto& q:fs)if(std::min(length({p.f[0]-q[0],p.f[1]-q[1]}),length({p.f[0]+q[0],p.f[1]+q[1]}))<sep)ok=false;
        if(ok){fs.push_back(p.f);if(fs.size()>modes)return {};}}
    return fs;
}
struct Site {int x,y;double u,v;size_t j;};
inline std::vector<Site> sites(int h,int w,int seed,int count,int dh=0,int dw=0){
    std::vector<Site> s; uint32_t rng=uint32_t(seed);
    if(dh<=0)dh=h;
    if(dw<=0)dw=w;
    for(int j=0;j<count;++j){
        rng=rng*1664525u+1013904223u;int x=(w-dw)/2+4+int((uint64_t(rng)*uint32_t(dw-8))>>32);
        rng=rng*1664525u+1013904223u;int y=(h-dh)/2+4+int((uint64_t(rng)*uint32_t(dh-8))>>32);
        s.push_back({x,y,x+.5-w*.5,y+.5-h*.5,size_t(y)*w+x});
    }
    return s;
}
inline Vec basis(const std::vector<XY>& fs,double x,double y){
    Vec a{};a[0]=1;for(size_t k=0;k<fs.size();++k){auto z=wave(tau*(fs[k][0]*x+fs[k][1]*y));a[1+2*k]=z.real();a[2+2*k]=z.imag();}return a;
}
inline Vec fit(const std::vector<Site>& s,const std::vector<XY>& fs,const std::vector<float>& frame,int color,const uint8_t (&cfa)[6][6]){
    Normal m;int n=1+2*int(fs.size());for(const auto& p:s){if(color>=0 && cfa[p.y%6][p.x%6]!=color)continue;
        m.add(basis(fs,p.u,p.v),frame[p.j],n);}
    Vec out{};m.finish(n,out);return out;
}
inline bool polish(std::vector<XY>& fs,int h,int w,const std::vector<Site>& s,const std::vector<float>& f,const uint8_t (&cfa)[6][6]){
    const int k=int(fs.size()),n=1+2*k;
    for(int it=0;it<12;++it){
        Vec p=fit(s,fs,f,-1,cfa),d{};Normal m;
        for(const auto& t:s){Vec row=basis(fs,t.u,t.v);double pred=p[0];
            for(int j=0;j<k;++j){int l=1+2*j;pred+=p[l]*row[l]+p[l+1]*row[l+1];
                double deriv=tau*(-p[l]*row[l+1]+p[l+1]*row[l]);
                row[n+2*j]=deriv*t.u/w;row[n+2*j+1]=deriv*t.v/h;}
            m.add(row,f[t.j]-pred,n+2*k);}
        if(!m.finish(n+2*k,d))return false;
        double upd=0;for(int j=0;j<k;++j){double dx=clamp(d[n+2*j],-.45,.45),dy=clamp(d[n+2*j+1],-.45,.45);
            fs[j][0]+=dx/w;fs[j][1]+=dy/h;upd+=std::abs(dx)+std::abs(dy);}
        if(upd<1e-8)break;
    }return true;
}
struct Fit {double dc;std::vector<Complex> z;double rms;};
inline Fit measure(const std::vector<Site>& train,const std::vector<Site>& valid,const std::vector<XY>& fs,
                   const std::vector<float>& f,int c,const uint8_t (&cfa)[6][6],int h,int w){
    const Vec v=fit(train,fs,f,c,cfa);Fit z{v[0],{},0};for(size_t k=0;k<fs.size();++k){
        z.z.push_back(Complex(v[1+2*k],-v[2+2*k])*wave(-tau*(fs[k][0]*w*.5+fs[k][1]*h*.5)));}
    int cnt=0;double ss=0;for(const auto& p:valid){if(c>=0&&cfa[p.y%6][p.x%6]!=c)continue;
        Vec a=basis(fs,p.u,p.v); double val=v[0];for(size_t l=1;l<=2*fs.size();++l)val+=a[l]*v[l];
        double e=val-f[p.j];ss+=e*e;++cnt;}z.rms=std::sqrt(ss/std::max(1,cnt));return z;
}
struct Vote {int u,v;double sign,w;};
inline std::vector<Vote> landmarks(const Burst& raw,const std::vector<Fit>& obs,const std::vector<XY>& fs,int hi,
                                   int h,int w,int axis,int fold){
    int n=int(raw.size()),lines=axis==0?w:h,along=axis==0?h:w,nc=1+2*int(fs.size());
    std::vector<int> idx;std::vector<Vec> b;
    // Uniform coverage plus near-sensor extrema; neither coordinate nor CFA species defines a landmark.
    const int step=std::max(1,along/320);
    int considered=0;
    Normal design;for(int t=3;t<along-3;++t){if(((t/8)&1)!=fold || (considered++)%step)continue;
        const Vec a=basis(fs,axis?double(t)+.5:0,axis?0:double(t)+.5);idx.push_back(t);b.push_back(a);design.add(a,0,nc);}
    if(int(idx.size())<2*nc)return {};
    for(int i=0;i<nc;++i)for(int j=i+1;j<nc;++j)design.g[i][j]=design.g[j][i];
    Vec loadr{},loadi{},wr{},wi{};loadr[1+2*hi]=1;loadi[2+2*hi]=-1;
    if(!solve(design.g,loadr,nc,wr)||!solve(design.g,loadi,nc,wi))return {};
    std::vector<Complex> tap(idx.size());for(size_t k=0;k<idx.size();++k)for(int l=0;l<nc;++l)tap[k]+=b[k][l]*Complex(wr[l],wi[l]);
    std::vector<std::vector<double>> env(n,std::vector<double>(lines));
    const int stride=std::max(1,lines/320);
    // For large frames sample local triples, rather than allowing the derivative baseline to grow.
    std::vector<int> chosen;for(int l=0;l<lines;++l)if(l%stride<=1||l%stride==stride-1||l>=lines-2)chosen.push_back(l);
    // Remove sub-bin estimation error: a small carrier error is a complex offset and a phase ramp.
    // Robust pair-of-halves background estimate is independent of the holdout lines. Localized
    // amplitude/phase landmarks survive; a constant spectrum yields only the measured noise floor.
    for(int k=0;k<n;++k){std::vector<Complex> ratio(static_cast<size_t>(lines));
        std::array<std::vector<double>,4> quadrants;
        for(int l:chosen){const Complex phase=wave(tau*(l+.5)*fs[hi][axis]);Complex val{};
            for(size_t j=0;j<idx.size();++j){size_t x=axis?size_t(l)*w+idx[j]:size_t(idx[j])*w+l;val+=double(raw[k][x])*tap[j];}
            ratio[l]=val/(obs[k].z[hi]*phase);int b=(l<lines/2)?0:2;
            quadrants[b].push_back(ratio[l].real());quadrants[b+1].push_back(ratio[l].imag());}
        const Complex left(median(quadrants[0]),median(quadrants[1])),right(median(quadrants[2]),median(quadrants[3]));
        for(int l:chosen){const double t=double(l+.5)*2/lines-.5;env[k][l]=std::abs(ratio[l]-(left+t*(right-left)));}}
    std::vector<double> dev;dev.reserve(chosen.size()*n);std::vector<double> col(static_cast<size_t>(n));
    for(int l:chosen){for(int k=0;k<n;++k)col[k]=env[k][l];double med=median(col);for(double v:col)dev.push_back(std::abs(v-med));}
    const double noise=1.5*median(dev)+1e-6;
    std::vector<Vote> votes;
    for(int l=0;l<lines;++l){
        if(l%stride!=0 && l!=lines-1)continue;
        double slope=0,abslope=0,lo=1e30,up=0;
        for(int k=0;k<n;++k){double gr=env[k][std::min(lines-1,l+1)]-env[k][std::max(0,l-1)];slope+=gr;abslope+=std::abs(gr);lo=std::min(lo,env[k][l]);up=std::max(up,env[k][l]);}
        if(up-lo<12*noise || std::abs(slope)<std::max(10*noise,.85*abslope))continue;
        for(int u=1;u<n;++u)for(int v=0;v<u;++v){double dd=env[u][l]-env[v][l];
            if(std::abs(dd)<std::max(5*noise,.08*(up-lo)))continue;
            votes.push_back({u,v,dd*slope<0?1.:-1.,std::min(5.,std::abs(dd)/(8*noise))});}
    }return votes;
}
inline double agreement(const std::vector<Vote>& v,const std::vector<XY>& d,int axis){
    if(v.size()<7)return -1;
    double num=0,den=0;
    for(const auto& a:v){num+=a.w*clamp(a.sign*(d[a.u][axis]-d[a.v][axis])/.075,-1.,1.);den+=a.w;}
    return num/den;
}
inline bool motion_rank(const std::vector<XY>& d){
    if(d.size()<4)return false;
    XY mu{};for(auto a:d){mu[0]+=a[0]/d.size();mu[1]+=a[1]/d.size();}
    double xx=0,yy=0,xy=0;for(auto a:d){double x=a[0]-mu[0],y=a[1]-mu[1];xx+=x*x;yy+=y*y;xy+=x*y;}
    return (xx+yy-std::hypot(xx-yy,2*xy))*.5/d.size()>.008;
}
inline int mirror(int x,int n){return std::abs(x) < n ? std::abs(x) : 2*(n-1)-std::abs(x);}
} // detail

inline bool has_candidate_carrier(const std::vector<float>& raw0,int h,int w){
    using namespace detail;
    if(h<48||w<48||raw0.size()<size_t(h)*w)return false;
    auto fs=detect(raw0,h,w);if(fs.size()<2)return false;
    int hi=-1,low=0;
    for(const auto& f:fs){double r=length(f);if(r>.27){if(hi>=0)return false;hi=1;}else if(r<.23)++low;else return false;}
    return hi>0 && low>0;
}

inline Plan prepare(int h,int w,const uint8_t (&cfa)[6][6],const Burst& raw,const Burst& fy,const Burst& fx,bool exclude_anchor_target=false){
    using namespace detail;
    Plan p;p.h=h;p.w=w;
    for(int r=0;r<6;++r)for(int c=0;c<6;++c)p.cfa[r][c]=cfa[r][c];
    if(h<48||w<48||raw.size()<4||raw.size()>64||fy.size()!=raw.size()||fx.size()!=raw.size())return p;
    const size_t pix=size_t(h)*w;for(const auto& a:raw)if(a.size()!=pix)return p;
    auto fs=detect(raw[0],h,w);if(fs.size()<2)return p;
    int hi=-1;std::vector<int> low;
    for(int k=0;k<int(fs.size());++k){
        double r=length(fs[k]);if(r>.27){if(hi>=0)return p;hi=k;}else if(r<.23)low.push_back(k);else return p;
    }if(hi<0||low.empty())return p;
    auto train=sites(h,w,11737,4500),test=sites(h,w,98623,2300);
    for(int side=192;side<h||side<w;side*=2) {
        int hh=std::min(h,side),ww=std::min(w,side);
        if(!polish(fs,hh,ww,sites(h,w,11737,2400,hh,ww),raw[0],cfa))return p;
        if(side>std::numeric_limits<int>::max()/2)break;
    }
    if(!polish(fs,h,w,train,raw[0],cfa))return p;
    std::vector<Fit> obs;double maxerr=0;
    for(const auto& a:raw){Fit z=measure(train,test,fs,a,-1,cfa,h,w);double amp=std::abs(z.z[hi]);
        if(!std::isfinite(z.rms)||amp<1e-5 || z.rms>.090*amp || amp>.55*std::abs(z.dc))return p;
        maxerr=std::max(maxerr,z.rms/amp);
        for(int c=0;c<3;++c){Fit cc=measure(train,test,fs,a,c,cfa,h,w);
            double err=std::abs(cc.dc-z.dc);for(size_t j=0;j<fs.size();++j)err=std::max(err,std::abs(cc.z[j]-z.z[j]));
            if(err>.055*amp || cc.rms>.105*amp)return p;}
        obs.push_back(std::move(z));}
    p.status=Plan::ambiguous;p.high=hi;p.raw_error=maxerr;
    std::vector<XY> lattice;
    for(int mx=-1;mx<=1;++mx)for(int my=-1;my<=1;++my){XY f{fs[hi][0]+mx,fs[hi][1]+my};
        if(std::max(std::abs(f[0]),std::abs(f[1]))<.9999){
            if(!mx&&!my)p.preview_index=int(p.aliases.size());
            p.aliases.push_back(f);lattice.push_back({double(mx),double(my)});}}
    // In a null space retain an explicit 1x box-consistent preview, instead of attenuating measured
    // native detail or distributing it across super-Nyquist aliases. The anchor fixes phase, all
    // exposures contribute the robust native amplitude. All geometry flags stay false in this case.
    if(p.preview_index>=0){std::vector<double> mags;
        const size_t k0 = (exclude_anchor_target && obs.size() > 1) ? 1 : 0;
        for(size_t k=k0;k<obs.size();++k)mags.push_back(std::abs(obs[k].z[hi]));
        double area=std::cos(tau*fs[hi][0]/4)*std::cos(tau*fs[hi][1]/4);
        p.preview_1x=median(mags)*obs[0].z[hi]/std::abs(obs[0].z[hi]);
        p.preview=p.preview_1x/area;}
    const int n=int(raw.size());
    std::vector<std::vector<double>> proj(n,std::vector<double>(fs.size()));
    for(int i=0;i<n;++i)for(size_t j=0;j<fs.size();++j)proj[i][j]=-std::arg(obs[i].z[j]/obs[0].z[j])/tau;
    double xx=0,yy=0,xy=0;for(int j:low){xx+=fs[j][0]*fs[j][0];yy+=fs[j][1]*fs[j][1];xy+=fs[j][0]*fs[j][1];}
    const double det=xx*yy-xy*xy;
    const bool twolow=low.size()>=2 && xx+yy-std::hypot(xx-yy,2*xy)>2*.006*.006;
    std::array<std::vector<Vote>,4> votes;
    int axis_only=-1;
    if(!twolow){
        for(int axis=0;axis<2;++axis)for(int fold=0;fold<2;++fold){
            int l=2*axis+fold;votes[l]=landmarks(raw,obs,fs,hi,h,w,axis,fold);p.votes[l]=int(votes[l].size());}
        const bool vx=p.votes[0]>=7 && p.votes[1]>=7,vy=p.votes[2]>=7 && p.votes[3]>=7;
        if(!vx&&!vy)return p;
        if(!vx||!vy){axis_only=vx?0:1;
            // In the quotient use a measured one-direction translation, and the native-band
            // representative on the unobserved axis. A single surviving fold is contradictory.
            if(p.votes[2*(1-axis_only)]>=7 || p.votes[2*(1-axis_only)+1]>=7)return p;}}
    struct Try {double quality;int ix;std::vector<XY> shift;};
    std::vector<Try> paths;
    for(int ai=0;ai<int(p.aliases.size());++ai){const XY f=p.aliases[ai];std::vector<XY>d(static_cast<size_t>(n));double re=0;bool ok=true;
        if(axis_only>=0 && std::abs(f[1-axis_only])>.5)continue;
        for(int k=0;k<n;++k){double zx=0,zy=0;for(int j:low){zx+=fs[j][0]*proj[k][j];zy+=fs[j][1]*proj[k][j];}
            if(twolow){d[k]={(yy*zx-xy*zy)/det,(xx*zy-xy*zx)/det};re+=std::pow(std::remainder(dot(f,d[k])-proj[k][hi],1.0)*tau,2);}
            else if(axis_only>=0){const double info=axis_only?yy:xx;if(info<.006*.006){ok=false;break;}
                d[k][axis_only]=(axis_only?zy:zx)/info;
                re+=std::pow(std::remainder(dot(f,d[k])-proj[k][hi],1.0)*tau,2);}
            else {double a=xx+f[0]*f[0],b=yy+f[1]*f[1],c=xy+f[0]*f[1],de=a*b-c*c;
                if(de<1e-10){ok=false;break;}double small=1e60;
                for(int t=-2;t<=2;++t){double g=proj[k][hi]+t,rx=zx+g*f[0],ry=zy+g*f[1];
                    XY dd{(b*rx-c*ry)/de,(a*ry-c*rx)/de};double ss=dot(dd,dd);
                    for(int j:low)ss+=4e4*std::pow(dot(fs[j],dd)-proj[k][j],2);
                    if(ss<small){small=ss;d[k]=dd;}}
            }
            if(length(d[k])>2.0){ok=false;break;}
        }if(!ok)continue;
        double quality=1-std::sqrt(re/n);
        if(axis_only>=0){for(int v=0;v<2;++v)quality=std::min(quality,agreement(votes[2*axis_only+v],d,axis_only));}
        else if(!twolow){quality=1;for(int i=0;i<4;++i)quality=std::min(quality,agreement(votes[i],d,i/2));}
        paths.push_back({quality,ai,std::move(d)});
    }
    if(paths.empty())return p;
    std::sort(paths.begin(),paths.end(),[](const auto& a,const auto& b){return a.quality>b.quality;});
    p.best=paths[0].quality;p.runner=paths.size()>1?paths[1].quality:-1;
    if(p.best<(twolow?.86:.90) || p.best-p.runner<(twolow?.17:.10))return p;
    if(axis_only<0 && !motion_rank(paths[0].shift))return p;
    if(axis_only>=0){double m=0,m2=0;for(auto d:paths[0].shift){m+=d[axis_only]/n;m2+=d[axis_only]*d[axis_only]/n;}
        if(m2-m*m<.008)return p;}
    const int picked=paths[0].ix;const XY f=p.aliases[picked];double ap=std::cos(tau*f[0]/4)*std::cos(tau*f[1]/4);
    if(ap<.27)return p;
    std::vector<Complex> ach; const int parity=(int(lattice[picked][0])+int(lattice[picked][1]))%2;
    Complex mean{}, mean_1x{};
    const int k_start = (exclude_anchor_target && n > 1) ? 1 : 0;
    const int n_eff_t = n - k_start;
    for(int k=0;k<n;++k){
        auto z_nat=obs[k].z[hi]*wave(tau*dot(f,paths[0].shift[k]));
        auto z=z_nat*(parity?-1.:1.);
        ach.push_back(z);
        if(k>=k_start){mean+=z/double(n_eff_t);mean_1x+=z_nat/double(n_eff_t);}
    }
    // Each complex amplitude is predicted by other frames. Geometry/landmarks are checked separately.
    Complex mean_all{};for(const auto& z:ach)mean_all+=z/double(n);
    double se=0,en=0;for(auto z:ach){se+=std::norm((z-mean_all)*(double(n)/(n-1)));en+=std::norm(z);}
    p.evidence_ratio=std::sqrt(se/std::max(1e-30,en));if(p.evidence_ratio>.15)return p;
    p.status=axis_only>=0?(axis_only?Plan::y_direction:Plan::x_direction):(twolow?Plan::low_geometry:Plan::envelope_geometry);
    p.selected=picked;p.shifts=std::move(paths[0].shift);p.target=mean/ap;p.target_1x=mean_1x;return p;
}

inline size_t apply_1x(float* rgb1,const Plan& p,int origin_y=0,int band_h=-1){
    using namespace detail;
    if(!rgb1||p.preview_index<0||p.preview_index>=int(p.aliases.size()))return 0;
    if(!p.certified()&&!p.directional())return 0;
    const int h=(band_h>0)?band_h:p.h,w=p.w;
    if(h<16||w<16||w!=p.w||origin_y<0||origin_y+h>p.h)return 0;
    const XY fnat=p.aliases[p.preview_index];
    const std::vector<XY> nat_list{fnat};
    // Fit carrier separately on each CFA phase class (ry, rx) in [0..P) x [0..P) so both missing-channel
    // attenuation AND periodic CFA sublattice sideband aliases are removed simultaneously on native 1x grids.
    int per=2;
    for(int r=0;r<6;++r)for(int c=0;c<6;++c)if(p.cfa[r][c]!=p.cfa[r&1][c&1])per=6;
    std::array<Normal,3> fit_glob;
    std::array<std::array<std::array<Normal,3>,6>,6> fit_sub{};
    std::array<std::array<int,6>,6> cnt_sub{};
    const int step_y=std::max(1,(h-8)/(64*per))*per;
    const int step_x=std::max(1,(w-8)/(64*per))*per;
    for(int ry=0;ry<per;++ry){
        for(int rx=0;rx<per;++rx){
            const int r0_mod = ((ry - ((origin_y + 4) % per)) % per + per) % per;
            for(int y=4+r0_mod;y<h-4;y+=step_y){
                const int gy = origin_y + y;
                for(int x=4+((rx-(4%per)+per)%per);x<w-4;x+=step_x){
                    const Vec a=basis(nat_list,double(x)+.5,double(gy)+.5);
                    const size_t idx=(size_t(y)*w+x)*3;
                    for(int ch=0;ch<3;++ch){
                        fit_glob[ch].add(a,rgb1[idx+ch],3);
                        fit_sub[ry][rx][ch].add(a,rgb1[idx+ch],3);
                    }
                    ++cnt_sub[ry][rx];
                }
            }
        }
    }
    std::array<Complex,3> delta_glob{};
    for(int ch=0;ch<3;++ch){
        Vec b{};if(!fit_glob[ch].finish(3,b))return 0;
        delta_glob[ch]=p.target_1x-Complex(b[1],-b[2]);
    }
    std::array<std::array<std::array<Complex,3>,6>,6> delta_sub{};
    for(int ry=0;ry<per;++ry){
        for(int rx=0;rx<per;++rx){
            for(int ch=0;ch<3;++ch){
                Vec b{};
                if(cnt_sub[ry][rx]>=16 && fit_sub[ry][rx][ch].finish(3,b)){
                    delta_sub[ry][rx][ch]=p.target_1x-Complex(b[1],-b[2]);
                }else{
                    delta_sub[ry][rx][ch]=delta_glob[ch];
                }
            }
        }
    }
    for(int y=0;y<h;++y){
        const int gy=origin_y+y;
        const int ry=gy%per;
        Complex z=wave(tau*(fnat[0]*.5+fnat[1]*(gy+.5))),step=wave(tau*fnat[0]);
        float* row=rgb1+size_t(y)*w*3;
        for(int x=0;x<w;++x){
            const auto& d3=delta_sub[ry][x%per];
            for(int ch=0;ch<3;++ch)row[3*x+ch]+=float((z*d3[ch]).real());
            z*=step;
        }
    }
    return size_t(h)*w;
}

// All 2x products share one center correction. Ring buffer stores 8 rows of horizontally resampled RGB.
inline size_t recenter(float* rgb,int h,int w){
    if(!rgb||h<3||w<3)return 0;
    const int hh=2*h,ww=2*w;const size_t row=size_t(ww)*3;
    std::array<double,8> weights{};double sum=0;
    for(int k=0;k<8;++k){double u=k-3.5;weights[k]=std::sin(tau*u/2)/(tau*u/2)*std::sin(tau*u/8)/(tau*u/8);sum+=weights[k];}
    for(auto& v:weights)v/=sum;
    std::vector<float> buf(row*8);
    std::array<int,8> key{};key.fill(-1);
    for(int r=0;r<hh;++r){
        std::array<const float*,8> ptr{};
        for(int k=0;k<8;++k){int j=detail::mirror(r+k-4,hh),slot=j%8;
            if(key[slot]!=j){const float* in=rgb+size_t(j)*row;float* u=buf.data()+size_t(slot)*row;
                for(int x=0;x<ww;++x){std::array<double,3> val{};for(int i=0;i<8;++i){int t=detail::mirror(x+i-4,ww);
                    for(int ch=0;ch<3;++ch)val[ch]+=weights[i]*in[3*t+ch];}
                    for(int ch=0;ch<3;++ch)u[3*x+ch]=float(val[ch]);}key[slot]=j;}
            ptr[k]=buf.data()+size_t(slot)*row;}
        float* dst=rgb+size_t(r)*row;for(size_t t=0;t<row;++t){double z=0;for(int k=0;k<8;++k)z+=weights[k]*ptr[k][t];dst[t]=float(z);}
    }return size_t(hh)*ww;
}
inline size_t apply(float* rgb,const Plan& p){
    using namespace detail;
    if(!rgb||p.aliases.empty())return 0;
    int h=2*p.h,w=2*p.w,na=int(p.aliases.size());
    const auto s=sites(h,w,401911,8500);const int nc=1+2*na;
    // Jointly fit all aliases in the *already centered* output (physical child centers, not index coordinates).
    std::array<Normal,3> fit_out;for(const auto& t:s){double x=(t.x+.5)*.5,y=(t.y+.5)*.5;Vec a=basis(p.aliases,x,y);
        for(int ch=0;ch<3;++ch)fit_out[ch].add(a,rgb[3*t.j+ch],nc);}
    std::vector<std::array<Complex,3>> delta(static_cast<size_t>(na));for(int ch=0;ch<3;++ch){Vec b{};if(!fit_out[ch].finish(nc,b))return 0;
        for(int j=0;j<na;++j){Complex wanted=(p.certified()||p.directional())?(j==p.selected?p.target:Complex{}):
            (j==p.preview_index?p.preview:Complex{});
            delta[j][ch]=wanted-Complex(b[1+2*j],-b[2+2*j]);}}
    for(int y=0;y<h;++y){std::array<Complex,4> z{},step{};for(int j=0;j<na;++j){
        z[j]=wave(tau*(p.aliases[j][0]*.25+p.aliases[j][1]*(y+.5)*.5));step[j]=wave(tau*p.aliases[j][0]*.5);}
        float* row=rgb+size_t(y)*w*3;for(int x=0;x<w;++x){for(int j=0;j<na;++j){
            for(int ch=0;ch<3;++ch)row[3*x+ch]+=float((z[j]*delta[j][ch]).real());
            z[j]*=step[j];}}}
    return size_t(h)*w;
}
// Spectral phase correction directly on pre-recenter 2x grid (native point coords ((x+1)/2, (y+1)/2)),
// enabling fused pre-recenter 4:3 decimation without a separate recenter pass.
inline size_t apply_pre_recenter_2x(float* rgb2,const Plan& p,int origin_y1=0,int band_h1=-1){
    using namespace detail;
    if(!rgb2||p.aliases.empty())return 0;
    const int h1=(band_h1>0)?band_h1:p.h;
    const int h=2*h1,w=2*p.w,na=int(p.aliases.size());
    if(h<16||w<16||origin_y1<0||origin_y1+h1>p.h)return 0;
    const int oy2=2*origin_y1;
    const auto s=sites(h,w,401911,8500);const int nc=1+2*na;
    std::array<Normal,3> fit_out;for(const auto& t:s){double x=(t.x+1.0)*.5,y=(oy2+t.y+1.0)*.5;Vec a=basis(p.aliases,x,y);
        for(int ch=0;ch<3;++ch)fit_out[ch].add(a,rgb2[3*t.j+ch],nc);}
    std::vector<std::array<Complex,3>> delta(static_cast<size_t>(na));for(int ch=0;ch<3;++ch){Vec b{};if(!fit_out[ch].finish(nc,b))return 0;
        for(int j=0;j<na;++j){Complex wanted=(p.certified()||p.directional())?(j==p.selected?p.target:Complex{}):
            (j==p.preview_index?p.preview:Complex{});
            delta[j][ch]=wanted-Complex(b[1+2*j],-b[2+2*j]);}}
    for(int y=0;y<h;++y){const double gy=(oy2+y+1.0)*.5;std::array<Complex,4> z{},step{};for(int j=0;j<na;++j){
        z[j]=wave(tau*(p.aliases[j][0]*.5+p.aliases[j][1]*gy));step[j]=wave(tau*p.aliases[j][0]*.5);}
        float* row=rgb2+size_t(y)*w*3;for(int x=0;x<w;++x){for(int j=0;j<na;++j){
            for(int ch=0;ch<3;++ch)row[3*x+ch]+=float((z[j]*delta[j][ch]).real());
            z[j]*=step[j];}}}
    return size_t(h)*w;
}
inline Result refine(float* rgb2,int h,int w,const uint8_t (&cfa)[6][6],const Burst& raw,const Burst& fy,const Burst& fx){
    Result r;if(!rgb2)return r;r.plan=prepare(h,w,cfa,raw,fy,fx);r.centered_pixels=recenter(rgb2,h,w);r.spectral_pixels=apply(rgb2,r.plan);return r;
}
} // nj_phase
