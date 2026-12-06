#include <time.h>
#pragma once

#include "heraw_hq_manifold.hpp"
#include "heraw_motion_surface_ref.hpp"
#include "heraw_suite_core.hpp"

namespace native_field {

#ifdef HQ_BROAD_FIELD
constexpr int pitch = 32;  // a larger accepted surface reduces parameter-estimation noise
#else
constexpr int pitch = 8;  // samples are native detector integrals, not output pixels
#endif
constexpr int tile = 96;
using Vec = std::array<double,6>;
using Matrix = std::array<Vec,6>;
inline Vec basis(double x, double y) { return {1.,x,y,x*x,x*y,y*y}; }
inline double dot(const Vec& a,const Vec& b) {
    double s=0.;for(int i=0;i<6;++i)s+=a[i]*b[i];return s;
}

struct SiteJet { Vec b;double shape; };
inline const auto& jets(){
    static const auto table=[] {
        std::array<std::array<SiteJet,4>,pitch*pitch> a{};
        for(int y=0;y<pitch;++y)for(int x=0;x<pitch;++x)for(int j=0;j<2;++j)for(int i=0;i<2;++i){
            const double v=double(y)/pitch-j,u=double(x)/pitch-i;
            a[y*pitch+x][j*2+i]={basis(u,v),(1.-std::abs(u))*(1.-std::abs(v))};
        }
        return a;
    }();
    return table;
}
struct Moments {
    // scale-free precision weighting; design is centered at each local CFA cell.
    Matrix g{}; Vec b{};
    double z2=0., expected=0., expected_sq=0.;
    void add(const Vec& f,double z,double q,double var) {
        const double w=q/var;z2+=w*z*z;expected+=q;expected_sq+=q*q;
        b[0]+=w*z;g[0][0]+=w;
        const double wf1=w*f[1];b[1]+=wf1*z;
        g[1][0]+=wf1;g[1][1]+=wf1*f[1];
        const double wf2=w*f[2];b[2]+=wf2*z;
        g[2][0]+=wf2;g[2][1]+=wf2*f[1];g[2][2]+=wf2*f[2];
        const double wf3=w*f[3];b[3]+=wf3*z;
        g[3][0]+=wf3;g[3][1]+=wf3*f[1];g[3][2]+=wf3*f[2];g[3][3]+=wf3*f[3];
        const double wf4=w*f[4];b[4]+=wf4*z;
        g[4][0]+=wf4;g[4][1]+=wf4*f[1];g[4][2]+=wf4*f[2];g[4][3]+=wf4*f[3];g[4][4]+=wf4*f[4];
        const double wf5=w*f[5];b[5]+=wf5*z;
        g[5][0]+=wf5;g[5][1]+=wf5*f[1];g[5][2]+=wf5*f[2];g[5][3]+=wf5*f[3];g[5][4]+=wf5*f[4];g[5][5]+=wf5*f[5];

    }
    bool solve(Vec& coef) const {
        if(expected*expected<12.*expected_sq || !expected) return false;
        double a[6][7]{};
        for(int i=0;i<6;++i){
            for(int j=0;j<6;++j)a[i][j]=g[std::max(i,j)][std::min(i,j)];
            a[i][6]=b[i];
        }
        for(int i=0;i<6;++i) {
            if(a[i][i]<1.e-8*g[0][0]) return false;
            for(int k=i+1;k<6;++k){
                const double t=a[k][i]/a[i][i];for(int j=i;j<=6;++j)a[k][j]-=t*a[i][j];
            }
        }
        for(int i=5;i>=0;--i){ double z=a[i][6];
            for(int k=i+1;k<6;++k)z-=a[i][k]*coef[k];
            coef[i]=z/a[i][i];
        }
        return true;
    }
    double residual(const Vec& a) const {
        double s=z2-2.*dot(b,a);
        for(int i=0;i<6;++i)for(int j=0;j<=i;++j)s+=(j==i?1.:2.)*g[i][j]*a[i]*a[j];
        return std::max(0.,s);
    }
};

#if defined(__clang__)
#define NF_NOINLINE [[clang::noinline]]
#elif defined(__GNUC__)
#define NF_NOINLINE __attribute__((noinline))
#else
#define NF_NOINLINE
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
using NF_D2 = float64x2_t;
inline NF_D2 nf_dup2(double x) noexcept { return vdupq_n_f64(x); }
inline NF_D2 nf_abs2(NF_D2 v) noexcept { return vabsq_f64(v); }
inline NF_D2 nf_fma2(NF_D2 c, NF_D2 a, NF_D2 b) noexcept { return vfmaq_f64(c, a, b); }
inline NF_D2 nf_fma2_n(NF_D2 c, NF_D2 a, double b) noexcept { return vfmaq_n_f64(c, a, b); }
inline NF_D2 nf_mul2_n(NF_D2 a, double b) noexcept { return vmulq_n_f64(a, b); }
inline double nf_lane(NF_D2 v, int i) noexcept { return i ? vgetq_lane_f64(v, 1) : vgetq_lane_f64(v, 0); }
#else
struct NF_D2 {
    double v[2]{0.0, 0.0};
    double& operator[](int i) noexcept { return v[i]; }
    double operator[](int i) const noexcept { return v[i]; }
    NF_D2 operator+(const NF_D2& o) const noexcept { return {{v[0]+o.v[0], v[1]+o.v[1]}}; }
    NF_D2 operator-(const NF_D2& o) const noexcept { return {{v[0]-o.v[0], v[1]-o.v[1]}}; }
    NF_D2 operator*(const NF_D2& o) const noexcept { return {{v[0]*o.v[0], v[1]*o.v[1]}}; }
    NF_D2 operator/(const NF_D2& o) const noexcept { return {{v[0]/o.v[0], v[1]/o.v[1]}}; }
    NF_D2 operator*(double s) const noexcept { return {{v[0]*s, v[1]*s}}; }
    NF_D2 operator/(double s) const noexcept { return {{v[0]/s, v[1]/s}}; }
    NF_D2& operator+=(const NF_D2& o) noexcept { v[0]+=o.v[0]; v[1]+=o.v[1]; return *this; }
};
inline NF_D2 operator-(double s, const NF_D2& o) noexcept { return {{s-o.v[0], s-o.v[1]}}; }
inline NF_D2 nf_dup2(double x) noexcept { return {{x, x}}; }
inline NF_D2 nf_abs2(NF_D2 x) noexcept { return {{std::fabs(x.v[0]), std::fabs(x.v[1])}}; }
inline NF_D2 nf_fma2(NF_D2 c, NF_D2 a, NF_D2 b) noexcept { return {{std::fma(a.v[0], b.v[0], c.v[0]), std::fma(a.v[1], b.v[1], c.v[1])}}; }
inline NF_D2 nf_fma2_n(NF_D2 c, NF_D2 a, double b) noexcept { return {{std::fma(a.v[0], b, c.v[0]), std::fma(a.v[1], b, c.v[1])}}; }
inline NF_D2 nf_mul2_n(NF_D2 a, double b) noexcept { return {{a.v[0]*b, a.v[1]*b}}; }
inline double nf_lane(NF_D2 v, int i) noexcept { return v.v[i]; }
#endif

struct OrderedJetRun {
    using V=NF_D2;
    struct Tap {double u,v,z,obw,var;};
    static constexpr int cap=32;
    Moments* dest[4]{};int count=0;Tap queue[cap];
    Moments discard[2]{};
    static V pair(double a,double b){return V{a,b};}
    static void store(V v,double& a,double& b){a=nf_lane(v,0);b=nf_lane(v,1);}
    NF_NOINLINE void emitrow(int j){
        struct Design {V f[6],q,w;double z;};
        Moments *l=dest[2*j],*r=dest[2*j+1];if(!l&&!r)return;
        Design d[cap];Moments& a=l?*l:discard[0],&b=r?*r:discard[1];
        V qsum=pair(a.expected,b.expected),qsq=pair(a.expected_sq,b.expected_sq),zsq=pair(a.z2,b.z2);
        V wsum=pair(a.g[0][0],b.g[0][0]),wsig=pair(a.b[0],b.b[0]);
        for(int i=0;i<count;i++){
            const auto& t=queue[i];auto& s=d[i];const auto u=pair(t.u,t.u-1.),v=nf_dup2(t.v-j);
            s.f[1]=u;s.f[2]=v;s.f[3]=u*u;s.f[4]=u*v;s.f[5]=v*v;s.z=t.z;
            s.q=((1.-nf_abs2(u))*(1.-nf_abs2(v)))*t.obw;s.w=s.q/t.var;
            qsum+=s.q;qsq=nf_fma2(qsq,s.q,s.q);zsq=nf_fma2_n(zsq,s.w*t.z,t.z);
            wsum+=s.w;wsig=nf_fma2_n(wsig,s.w,t.z);
        }
        store(qsum,a.expected,b.expected);store(qsq,a.expected_sq,b.expected_sq);store(zsq,a.z2,b.z2);
        store(wsum,a.g[0][0],b.g[0][0]);store(wsig,a.b[0],b.b[0]);
        auto column=[&]<int K>(){
            V rhs=pair(a.b[K],b.b[K]),first=pair(a.g[K][0],b.g[K][0]),g[K];
            for(int l=1;l<=K;l++)g[l-1]=pair(a.g[K][l],b.g[K][l]);
            for(int i=0;i<count;i++){const auto& s=d[i];const V wf=s.w*s.f[K];rhs=nf_fma2_n(rhs,wf,s.z);first+=wf;
                for(int l=1;l<=K;l++)g[l-1]=nf_fma2(g[l-1],wf,s.f[l]);}
            store(rhs,a.b[K],b.b[K]);store(first,a.g[K][0],b.g[K][0]);
            for(int l=1;l<=K;l++)store(g[l-1],a.g[K][l],b.g[K][l]);
        };
        column.template operator()<1>();column.template operator()<2>();column.template operator()<3>();
        column.template operator()<4>();column.template operator()<5>();
    }
    void flush(){if(count){emitrow(0);emitrow(1);count=0;}}
    void add(Moments* a,Moments* b,Moments* c,Moments* d,double u,double v,double z,double w,double var){
        if(count && (a!=dest[0] || (!a&&(b!=dest[1]||c!=dest[2]||d!=dest[3])) || count==cap))flush();
        dest[0]=a;dest[1]=b;dest[2]=c;dest[3]=d;queue[count++]={u,v,z,w,var};
    }
};

struct NodeDuo {
    using V=NF_D2;
    V g[21]{},b[6]{},z2{},expect{},qsq{};
    static inline V pair(double l,double r){return V{l,r};}
    inline void add(const Vec& f,V zz,V q,V vv){
        const V w=q/vv,wz=w*zz;
        expect=expect+q;qsq=nf_fma2(qsq,q,q);z2=nf_fma2(z2,wz,zz);
        b[0]=nf_fma2(b[0],w,zz);g[0]=g[0]+w;
        int k=1;for(int i=1;i<6;i++){
            V u=nf_mul2_n(w,f[i]);b[i]=nf_fma2(b[i],u,zz);g[k]=g[k]+u;++k;
            for(int j=1;j<=i;j++,k++)g[k]=nf_fma2_n(g[k],u,f[j]);
        }
    }
    void store(Moments &a,Moments &b0)const{
        auto take=[](V v,double &a,double &b){a=nf_lane(v,0);b=nf_lane(v,1);};
        take(z2,a.z2,b0.z2);take(expect,a.expected,b0.expected);take(qsq,a.expected_sq,b0.expected_sq);
        int k=0;for(int i=0;i<6;i++){take(b[i],a.b[i],b0.b[i]);for(int j=0;j<=i;j++,k++)take(g[k],a.g[i][j],b0.g[i][j]);}
    }
};
struct StaticPacket{
    using V=NF_D2;
    struct Tap{V z,weight,var;int index;};
    static constexpr int cap=32;
    Tap list[cap];NodeDuo* dest[4]{};int n=0;
    NF_NOINLINE void apply(NodeDuo& p,int corner){
        struct Lane {V w,z;const Vec* f;};
        Lane set[cap];V expected=p.expect,ss=p.qsq,z2=p.z2,g0=p.g[0],b0=p.b[0];
        for(int i=0;i<n;i++){
            const auto& t=list[i];const auto& f=jets()[t.index][corner];const V q=t.weight*f.shape,w=q/t.var;
            set[i]={w,t.z,&f.b};expected+=q;ss=nf_fma2(ss,q,q);z2=nf_fma2(z2,w*t.z,t.z);
            g0+=w;b0=nf_fma2(b0,w,t.z);
        }
        p.expect=expected;p.qsq=ss;p.z2=z2;p.g[0]=g0;p.b[0]=b0;
        auto col=[&]<int I>(){
            constexpr int pos=I*(I+1)/2;V rhs=p.b[I],first=p.g[pos],g[I];
            for(int j=1;j<=I;j++)g[j-1]=p.g[pos+j];
            for(int k=0;k<n;k++){const auto& t=set[k];const auto& f=*t.f;V wf=t.w*f[I];
                rhs=nf_fma2(rhs,wf,t.z);first+=wf;
                for(int j=1;j<=I;j++)g[j-1]=nf_fma2_n(g[j-1],wf,f[j]);}
            p.b[I]=rhs;p.g[pos]=first;for(int j=1;j<=I;j++)p.g[pos+j]=g[j-1];
        };
        col.template operator()<1>();col.template operator()<2>();col.template operator()<3>();col.template operator()<4>();col.template operator()<5>();
    }
    void flush(){if(!n)return;for(int j=0;j<4;j++)if(dest[j])apply(*dest[j],j);n=0;}
    void add(NodeDuo** d,int x,int y,V z,V weight,V var){
        if(n && (n==cap || d[0]!=dest[0]||(!d[0]&&(d[1]!=dest[1]||d[2]!=dest[2]||d[3]!=dest[3]))))flush();
        if(!n)std::copy_n(d,4,dest);
        list[n++]={z,weight,var,y*pitch+x};
    }
};

struct Patch {
    Vec coef{};
    double trust=0., var=0., ne=0.;
#ifdef HQ_CROSS_POWER
    std::array<Vec,2> folds{};
#endif
};

inline Patch field(const std::array<Moments,3>& z,int n) {
    // The anchor and two disjoint groups each estimate independent optical jets.
    Vec f[3]{}; Patch p;
    for(int k=0;k<3;++k) if(!z[k].solve(f[k]))return p;
    const int count[3]={(n-1+1)/2,(n-1)/2,1};
    double evidence=0.;
    for(int k=0;k<3;++k) {
        const int other=(k==0?1:0);
        // Held-out chi-square: account for estimated reference degrees of freedom
        // and sampling error; a structured residual bigger than shot/read noise
        // relative to final averaged noise bounds the admissible transfer.
        const double n_other=z[other].expected*z[other].expected/z[other].expected_sq;
        const double se=std::sqrt(2.*z[k].expected_sq)/z[k].expected;
        const double ratio=z[k].residual(f[other])/z[k].expected;
        evidence=std::max(evidence,ratio-1.-6./n_other-2.*se);
    }
    // Inverse-variance mixture is the sufficient-statistic combination when
    // all shutters see the same scene. Solve once more on joint normal equations.
    Moments all{};
    for(int k=0;k<3;++k) {
        auto& m=z[k];
        for(int i=0;i<6;++i){all.b[i]+=m.b[i];for(int j=0;j<=i;++j)all.g[i][j]+=m.g[i][j];}
        all.expected+=m.expected;all.expected_sq+=m.expected_sq;
    }
    if(!all.solve(p.coef))return {};
    // Effective shutter count (rather than number of pixels) for output risk.
    double effden=0.;
    for(int k=0;k<3;++k)effden+=z[k].g[0][0]*z[k].g[0][0]/std::max(1,count[k]);
    p.ne=all.g[0][0]*all.g[0][0]/effden;
    p.var=all.expected/all.g[0][0];
    p.trust=1./(1.+p.ne*evidence);
    p.trust*=p.trust;
#ifdef HQ_CROSS_POWER
    p.folds={f[0],f[1]};
#endif
    return p;
}

#ifdef HQ_CROSS_POWER
// Evaluate omitted texture independently of ANY output image. Two disjoint
// photon groups are registered into native 2x2 cells; their separate fitted
// quadratics are subtracted at the actual subpixel locations of the taps.
struct Subcell {
    double m=0., z=0., x=0., y=0., xx=0., xy=0., yy=0.;
    void add(double u,double v,double val,double mass) {
        m+=mass;z+=mass*val;x+=mass*u;y+=mass*v;xx+=mass*u*u;xy+=mass*u*v;yy+=mass*v*v;
    }
    void normalize(){z/=m;x/=m;y/=m;xx/=m;xy/=m;yy/=m;}
    double residual(double dx,double dy,const Vec& f) const {
        const double a=x,b=y;
        const Vec q{1.,dx+a,dy+b,dx*dx+2*dx*a+xx,dx*dy+dy*a+dx*b+xy,dy*dy+2*dy*b+yy};
        return z-dot(q,f);
    }
};
struct Subgrid {
    std::array<std::array<std::vector<Subcell>,2>,3> lanes;
    explicit Subgrid(size_t n){for(auto& c:lanes)for(auto& f:c)f.resize(n);}
};
struct StaticSubcells{
    struct Point{double m=0.,z=0.;};
    struct Lane{std::vector<Point> p[2];std::vector<double> aux[2][3];int select[3]{},bits[3]{},num=0,add[4]{};};
    std::array<Lane,3> cs;
    void init(size_t n,const uint8_t cfa[6][6]){
        for(int c=0;c<3;c++){auto& lane=cs[c];int mask=0;
            for(int y=0;y<2;y++)for(int x=0;x<2;x++)if(cfa[y][x]==c)mask|=1<<(y*2+x);
            const int states[3]={mask&5,mask&3,mask&1};
            for(int j=0;j<3;j++){const int v=states[j];
                if(!v){lane.select[j]=-2;continue;}if(v==mask){lane.select[j]=-1;continue;}
                int a=0;while(a<lane.num&&lane.bits[a]!=v)++a;
                if(a==lane.num)lane.bits[lane.num++]=v;
                lane.select[j]=a;
            }
            for(int k=0;k<4;k++)for(int j=0;j<lane.num;j++)if(lane.bits[j]&(1<<k))lane.add[k]|=1<<j;
            for(int f=0;f<2;f++){lane.p[f].resize(n);for(int aux=0;aux<lane.num;aux++)lane.aux[f][aux].resize(n);}
        }
    }
    void add(int c,int phase,int fold,size_t i,double val,double mass){
        auto& l=cs[c];auto& m=l.p[fold][i];m.m+=mass;m.z+=mass*val;
        int bits=l.add[phase];
        while(bits){int bit=__builtin_ctz(unsigned(bits));bits&=bits-1;l.aux[fold][bit][i]+=mass;}
    }
    void finish(){
        for(auto& l:cs)for(size_t i=0;i<l.p[0].size();i++){
            auto& a=l.p[0][i];auto& b=l.p[1][i];
            if(a.m<=0.||b.m<=0.){a.m=0.;continue;}
            double root=std::sqrt(a.m*b.m);
            for(int f=0;f<2;f++){auto& t=l.p[f][i];t.z/=t.m;for(int j=0;j<l.num;j++)l.aux[f][j][i]/=t.m;}
            b.m=root;
        }
    }
    double eval(size_t i,int c,int f,double dx,double dy,const Vec& p)const{
        const auto& l=cs[c];const auto& pt=l.p[f][i];
        auto mass=[&](int k){int j=l.select[k];return j==-2?0.:j==-1?1.:l.aux[f][j][i];};
        double mx=mass(0),my=mass(1),both=mass(2),a=mx?-mx/double(pitch):0.,b=my?-my/double(pitch):0.;
        const Vec q{1.,dx+a,dy+b,dx*dx+2*dx*a+mx/double(pitch*pitch),
            dx*dy+dy*a+dx*b+both/double(pitch*pitch),dy*dy+2*dy*b+my/double(pitch*pitch)};
        return pt.z-dot(q,p);
    }
};

inline double subcell_trust(const Subgrid& z,int h,int w,int oy,int ox,int gy,int gx,int c,const Patch& p) {
    constexpr int half=pitch/2, size=2*half, groups=size/4;
    std::array<double,groups*groups> cross{},mass{};
    // An 8x8 native block is one cluster in the SE so neighbouring raw phases
    // and sub-pixel registration errors need not be statistically independent.
    for(int i=0;i<size;++i)for(int j=0;j<size;++j){
        const int y=gy*half+i-half-oy,x=gx*half+j-half-ox;
        if(y<0 || x<0 || y>=h || x>=w)continue;
        const size_t i0=size_t(y)*w+x;const auto& a0=z.lanes[c][0][i0];const auto& b0=z.lanes[c][1][i0];
        if(a0.m<=0.)continue;
        const double dy=(i-half+.5)/half,dx=(j-half+.5)/half;
        const double a=a0.residual(dx,dy,p.folds[0]), b=b0.residual(dx,dy,p.folds[1]);
        const double m=(1.-std::abs(dx))*(1.-std::abs(dy))*b0.m;
        const int k=(i/4)*groups+j/4;
        cross[k]+=m*a*b;mass[k]+=m;
    }
    double M=0.,P=0.;for(size_t k=0;k<mass.size();++k){M+=mass[k];P+=cross[k];}
    if(!(M>0))return 0.;
    const double mean=P/M;
    double sq=0.,m2=0.;for(size_t k=0;k<mass.size();++k){
        const double t=cross[k]-mean*mass[k];sq+=t*t;m2+=mass[k]*mass[k];
    }
    const double ne=M*M/std::max(1.e-30,m2);
    if(ne<=2.)return 0.;
    const double se=std::sqrt(sq*ne/(ne-1.))/M;
    const double zscore=std::max(0.,mean/(se+1.e-18)-2.);
    return 1./(1.+zscore*zscore);
}
inline double stationary_trust(const StaticSubcells& z,int h,int w,int oy,int ox,int gy,int gx,int c,const Patch& p) {
    constexpr int half=pitch/2, size=2*half, groups=size/4;
    std::array<double,groups*groups> cross{},mass{};
    // An 8x8 native block is one cluster in the SE so neighbouring raw phases
    // and sub-pixel registration errors need not be statistically independent.
    for(int i=0;i<size;++i)for(int j=0;j<size;++j){
        const int y=gy*half+i-half-oy,x=gx*half+j-half-ox;
        if(y<0 || x<0 || y>=h || x>=w)continue;
        const size_t i0=size_t(y)*w+x;const auto& a0=z.cs[c].p[0][i0];const auto& b0=z.cs[c].p[1][i0];
        if(a0.m<=0.)continue;
        const double dy=(i-half+.5)/half,dx=(j-half+.5)/half;
        const double a=z.eval(i0,c,0,dx,dy,p.folds[0]), b=z.eval(i0,c,1,dx,dy,p.folds[1]);
        const double m=(1.-std::abs(dx))*(1.-std::abs(dy))*b0.m;
        const int k=(i/4)*groups+j/4;
        cross[k]+=m*a*b;mass[k]+=m;
    }
    double M=0.,P=0.;for(size_t k=0;k<mass.size();++k){M+=mass[k];P+=cross[k];}
    if(!(M>0))return 0.;
    const double mean=P/M;
    double sq=0.,m2=0.;for(size_t k=0;k<mass.size();++k){
        const double t=cross[k]-mean*mass[k];sq+=t*t;m2+=mass[k]*mass[k];
    }
    const double ne=M*M/std::max(1.e-30,m2);
    if(ne<=2.)return 0.;
    const double se=std::sqrt(sq*ne/(ne-1.))/M;
    const double zscore=std::max(0.,mean/(se+1.e-18)-2.);
    return 1./(1.+zscore*zscore);
}
#endif

struct DonorRange{int y0,x0,y1,x1;};
inline DonorRange source_range(int Hh,int Wh,int tile_y0,int tile_x0,int th,int tw,bool is_static_zero,
            const float* fy_h,const float* fx_h,bool has_lca_ois,int shutter,const float* lca_coeffs,
            const std::vector<float>* frame_ois_shifts,float opt_cy_1x,float opt_cx_1x,float inv_opt_r_1x){
    // Estimate bounding box in donor frame from anchor tile flow
    float min_dy = 0.0f, max_dy = 0.0f, min_dx = 0.0f, max_dx = 0.0f;
    if (!is_static_zero && fy_h && fx_h) {
        min_dy = 1e9f; max_dy = -1e9f; min_dx = 1e9f; max_dx = -1e9f;
        const int hr0 = std::clamp(tile_y0 / 2, 0, Hh - 1);
        const int hr1 = std::clamp((tile_y0 + th) / 2, hr0 + 1, Hh);
        const int hc0 = std::clamp(tile_x0 / 2, 0, Wh - 1);
        const int hc1 = std::clamp((tile_x0 + tw) / 2, hc0 + 1, Wh);
        for (int r = hr0; r < hr1; ++r) {
            for (int c = hc0; c < hc1; ++c) {
                const size_t hi = static_cast<size_t>(r) * static_cast<size_t>(Wh) + static_cast<size_t>(c);
                const float dy = 2.0f * fy_h[hi];
                const float dx = 2.0f * fx_h[hi];
                min_dy = std::min(min_dy, dy); max_dy = std::max(max_dy, dy);
                min_dx = std::min(min_dx, dx); max_dx = std::max(max_dx, dx);
            }
        }
    }
    if (has_lca_ois) {
        const float ry_c = static_cast<float>(tile_y0) + 0.5f * static_cast<float>(th) - opt_cy_1x;
        const float rx_c = static_cast<float>(tile_x0) + 0.5f * static_cast<float>(tw) - opt_cx_1x;
        const float rn_c = (rx_c * inv_opt_r_1x) * (rx_c * inv_opt_r_1x) + (ry_c * inv_opt_r_1x) * (ry_c * inv_opt_r_1x);
        float max_ch_pad = 0.0f;
        for (int b = 0; b < 2; ++b) {
            const float lca = (lca_coeffs && inv_opt_r_1x > 0.0f) ? (lca_coeffs[b * 2] + lca_coeffs[b * 2 + 1] * rn_c) : 0.0f;
            const float ois_y = (frame_ois_shifts && frame_ois_shifts->size() >= static_cast<size_t>(shutter + 1) * 4u)
                ? (*frame_ois_shifts)[static_cast<size_t>(shutter) * 4u + static_cast<size_t>(b * 2)] : 0.0f;
            const float ois_x = (frame_ois_shifts && frame_ois_shifts->size() >= static_cast<size_t>(shutter + 1) * 4u)
                ? (*frame_ois_shifts)[static_cast<size_t>(shutter) * 4u + static_cast<size_t>(b * 2 + 1)] : 0.0f;
            max_ch_pad = std::max(max_ch_pad, std::max(std::fabs(lca * ry_c + ois_y), std::fabs(lca * rx_c + ois_x)) + 1.0f);
        }
        min_dy -= max_ch_pad; max_dy += max_ch_pad;
        min_dx -= max_ch_pad; max_dx += max_ch_pad;
    }
    const int dy0 = std::max(0, (static_cast<int>(std::floor(tile_y0 + min_dy)) - 4) / 2);
    const int dy1 = std::min(Hh, (static_cast<int>(std::ceil(tile_y0 + th + max_dy)) + 5) / 2);
    const int dx0 = std::max(0, (static_cast<int>(std::floor(tile_x0 + min_dx)) - 4) / 2);
    const int dx1 = std::min(Wh, (static_cast<int>(std::ceil(tile_x0 + tw + max_dx)) + 5) / 2);

    return {dy0,dx0,dy1,dx1};
}

template<class Emit> inline void visit_native(
    const float* donor_raw, int H1, int W1, const uint8_t cfa6x6[6][6],
    const float* fy_h, const float* fx_h, const float* mw_h, bool is_static_zero,
    int tile_y0, int tile_x0, int th, int tw,
    int shutter, float sat_ceil,
    Emit&& emit,
    const float* lca_coeffs = nullptr,
    const std::vector<float>* frame_ois_shifts = nullptr,
    float opt_cy_1x = 0.0f, float opt_cx_1x = 0.0f, float inv_opt_r_1x = 0.0f,const DonorRange* override_range=nullptr
) {
    const int Hh = H1 / 2, Wh = W1 / 2;
    if (!donor_raw || Hh <= 0 || Wh <= 0 || th <= 0 || tw <= 0) return;
    const bool has_lca_ois = (lca_coeffs != nullptr && inv_opt_r_1x > 0.0f) ||
                             (frame_ois_shifts != nullptr && frame_ois_shifts->size() >= static_cast<size_t>(shutter + 1) * 4u);

    const auto source=override_range?*override_range:source_range(Hh,Wh,tile_y0,tile_x0,th,tw,is_static_zero,
        fy_h,fx_h,has_lca_ois,shutter,lca_coeffs,frame_ois_shifts,opt_cy_1x,opt_cx_1x,inv_opt_r_1x);
    const auto [dy0,dx0,dy1,dx1]=source;
    if(dy1<=dy0||dx1<=dx0)return;

    constexpr int bxw=16,byh=8;
    const int bxs=(dx1-dx0+bxw-1)/bxw,bys=(dy1-dy0+byh-1)/byh;
    std::vector<uint8_t> proof(size_t(bxs)*bys);
    for(int by=0;by<bys;++by)for(int bx=0;bx<bxs;++bx){
        const int x0=std::max(0,dx0+bx*bxw-1),x1=std::min(Wh,dx0+(bx+1)*bxw+1);
        const int y0=std::max(0,dy0+by*byh-1),y1=std::min(Hh,dy0+(by+1)*byh+1);
        uint32_t any=0,wm=0;
        if(!is_static_zero)for(int y=y0;y<y1;++y){
            size_t off=size_t(y)*Wh;
            for(int x=x0;x<x1;++x){
                if(fy_h)any|=std::bit_cast<uint32_t>(fy_h[off+x])<<1;
                if(fx_h)any|=std::bit_cast<uint32_t>(fx_h[off+x])<<1;
                if(mw_h)wm|=std::bit_cast<uint32_t>(mw_h[off+x])^0x3f800000u;
            }
        }
        proof[size_t(by)*bxs+bx]=(any==0?1:0)|(wm==0?2:0);
    }
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            const int color=int(cfa6x6[j][i]);
            const bool is_rb = has_lca_ois && (color == 0 || color == 2);
            const int b_ch = (color == 2) ? 1 : 0;
            const float k1_ch = (is_rb && lca_coeffs && inv_opt_r_1x > 0.0f) ? lca_coeffs[b_ch * 2] : 0.0f;
            const float k2_ch = (is_rb && lca_coeffs && inv_opt_r_1x > 0.0f) ? lca_coeffs[b_ch * 2 + 1] : 0.0f;
            const float ois_dy = (is_rb && frame_ois_shifts && frame_ois_shifts->size() >= static_cast<size_t>(shutter + 1) * 4u)
                ? (*frame_ois_shifts)[static_cast<size_t>(shutter) * 4u + static_cast<size_t>(b_ch * 2)] : 0.0f;
            const float ois_dx = (is_rb && frame_ois_shifts && frame_ois_shifts->size() >= static_cast<size_t>(shutter + 1) * 4u)
                ? (*frame_ois_shifts)[static_cast<size_t>(shutter) * 4u + static_cast<size_t>(b_ch * 2 + 1)] : 0.0f;
            for (int ry = dy0; ry < dy1; ++ry) {
                const int yd = 2 * ry + j;
                const float* rptr = donor_raw + static_cast<size_t>(yd) * static_cast<size_t>(W1);
                int rx=dx0;
#if defined(__aarch64__)
                if(!is_static_zero && fy_h && fx_h && size_t(Hh)*Wh<INT32_MAX && W1<(1<<22)&&H1<(1<<22)){
                    using F=float32x4_t;using IV=int32x4_t;
                    const F zero=vdupq_n_f32(0.f),one=vdupq_n_f32(1.f),half=vdupq_n_f32(.5f),ybase=vdupq_n_f32(float(yd));
                    const F fwh=vdupq_n_f32(float(Wh-1)),fhh=vdupq_n_f32(float(Hh-1));
                    const IV step={0,2,4,6};
                    struct Stencil{IV id,ix,iy;F wx,wy;};
                    auto stencil=[&](F y,F x){
                        auto xx=vminq_f32(fwh,vmaxq_f32(zero,vfmsq_n_f32(vmulq_n_f32((x+half),.5f),one,.5f)));
                        auto yy=vminq_f32(fhh,vmaxq_f32(zero,vfmsq_n_f32(vmulq_n_f32((y+half),.5f),one,.5f)));
                        IV ix=vcvtq_s32_f32(xx),iy=vcvtq_s32_f32(yy);
                        return Stencil{iy*Wh+ix,ix,iy,xx-vcvtq_f32_s32(ix),yy-vcvtq_f32_s32(iy)};
                    };
                    auto sample4=[&](const float* field,const Stencil& p){
                        const IV dx=vreinterpretq_s32_u32(vcltq_s32(p.ix,vdupq_n_s32(Wh-1)))&1;
                        const IV dy=vreinterpretq_s32_u32(vcltq_s32(p.iy,vdupq_n_s32(Hh-1)))&Wh;
                        auto load=[&](IV k){return F{field[k[0]],field[k[1]],field[k[2]],field[k[3]]};};
                        F a,b,c,d;
                        if(p.id[0]+1==p.id[1]&&p.id[0]+2==p.id[2]&&p.id[0]+3==p.id[3]&&p.ix[0]+4<Wh&&p.iy[0]+1<Hh){
                            const float* row=field+p.id[0];a=vld1q_f32(row);b=vld1q_f32(row+1);c=vld1q_f32(row+Wh);d=vld1q_f32(row+Wh+1);
                        }else{a=load(p.id);b=load(p.id+dx);c=load(p.id+dy);d=load(p.id+dy+dx);}
                        return vfmaq_f32(p.wy*vfmaq_f32(c,p.wx,d-c),one-p.wy,vfmaq_f32(a,p.wx,b-a));
                    };
                    for(;rx+4<=dx1;rx+=4){
                        const auto cls=proof[size_t((ry-dy0)/byh)*bxs+(rx-dx0)/bxw];
                        const int base=2*rx+i;const F xb=vcvtq_f32_s32(vdupq_n_s32(base)+step),rv=vld2q_f32(rptr+base-(i!=0)).val[i];
                        F ax=xb,ay=ybase,ww=one;
                        const bool undeformed=(cls&1) && k1_ch==0.f && k2_ch==0.f && ois_dy==0.f && ois_dx==0.f;
                        if(!undeformed){
                            for(int it=0;it<2;it++){
                                F fx,fy;
                                if(it==0 && ry>=1 && ry+1<Hh && rx>=1 && rx+4<Wh){
                                    const int bx=rx-(i==0),by=ry-(j==0);
                                    const float wx=i?.25f:.75f,wy=j?.25f:.75f;
                                    auto first=[&](const float* p){
                                        const float* a=p+size_t(by)*Wh+bx;auto r0=vld1q_f32(a),r1=vld1q_f32(a+1),s0=vld1q_f32(a+Wh),s1=vld1q_f32(a+Wh+1);
                                        return vfmaq_n_f32(vfmaq_n_f32(s0,s1-s0,wx)*wy,vfmaq_n_f32(r0,r1-r0,wx),1.f-wy);
                                    };
                                    fx=2.f*first(fx_h);fy=2.f*first(fy_h);
                                }else{const auto p=stencil(ay,ax);fx=2.f*sample4(fx_h,p);fy=2.f*sample4(fy_h,p);}
                                F lx=zero,ly=zero;
                                if(is_rb){
                                    const F dx=ax-opt_cx_1x,dy=ay-opt_cy_1x,xx=dx*inv_opt_r_1x,yy=dy*inv_opt_r_1x;
                                    const F rn=vfmaq_f32(yy*yy,xx,xx),lc=vfmaq_n_f32(vdupq_n_f32(k1_ch),rn,k2_ch);
                                    lx=vfmaq_f32(vdupq_n_f32(ois_dx),lc,dx);ly=vfmaq_f32(vdupq_n_f32(ois_dy),lc,dy);
                                }
                                ax=(xb-fx)-lx;ay=(ybase-fy)-ly;
                            }
                        }
                        if(mw_h&&(!undeformed||!(cls&2)))ww=sample4(mw_h,stencil(ay,ax));
                        const F xx=ax-float(tile_x0),yy=ay-float(tile_y0);
                        auto ok=vcltq_f32(rv,vdupq_n_f32(sat_ceil))&vcgeq_f32(rv,vdupq_n_f32(-FLT_MAX))&
                            vcgtq_f32(ww,vdupq_n_f32(.05f))&vcgeq_f32(xx,vdupq_n_f32(-.25f))&vcgeq_f32(yy,vdupq_n_f32(-.25f))&
                            vcleq_f32(xx,vdupq_n_f32(float(tw)-.5005f))&vcleq_f32(yy,vdupq_n_f32(float(th)-.5005f));
                        for(int l=0;l<4;l++)if(ok[l])emit(color,xx[l],yy[l],ww[l],rv[l]);
                    }
                }
#endif

                for(;rx<dx1;++rx){
                    const int xd = 2 * rx + i;
                    const float rv = rptr[xd];
                    if (!std::isfinite(rv) || rv >= sat_ceil) continue;
                    const auto cls=proof[size_t((ry-dy0)/byh)*bxs+(rx-dx0)/bxw];
                    if((cls&1) && k1_ch==0.f && k2_ch==0.f && ois_dy==0.f && ois_dx==0.f){
                        const int yy=yd-tile_y0,xx=xd-tile_x0;
                        if((unsigned)xx<(unsigned)tw && (unsigned)yy<(unsigned)th){
                            const float ww=(cls&2)?1.f:heraw_motion_surface::detail::sample_clamped(
                                mw_h,Hh,Wh,(float(xd)+.5f)*.5f-.5f,(float(yd)+.5f)*.5f-.5f);
                            if(ww>.05f)emit(color,float(xx),float(yy),ww,rv);
                        }
                        continue;
                    }
                    float ax = static_cast<float>(xd);
                    float ay = static_cast<float>(yd);
                    float w = 1.0f;
                    if ((!is_static_zero && fy_h && fx_h) || is_rb) {
                        for (int it = 0; it < 2; ++it) {
                            const float xh = (ax + 0.5f) * 0.5f - 0.5f;
                            const float yh = (ay + 0.5f) * 0.5f - 0.5f;
                            const float fx_v = (!is_static_zero && fx_h) ? (2.0f * heraw_motion_surface::detail::sample_clamped(fx_h, Hh, Wh, xh, yh)) : 0.0f;
                            const float fy_v = (!is_static_zero && fy_h) ? (2.0f * heraw_motion_surface::detail::sample_clamped(fy_h, Hh, Wh, xh, yh)) : 0.0f;
                            float lca_dx = 0.0f, lca_dy = 0.0f;
                            if (is_rb) {
                                const float dy_opt = ay - opt_cy_1x, dx_opt = ax - opt_cx_1x;
                                const float rn = (dx_opt * inv_opt_r_1x) * (dx_opt * inv_opt_r_1x) +
                                                 (dy_opt * inv_opt_r_1x) * (dy_opt * inv_opt_r_1x);
                                const float lca = k1_ch + k2_ch * rn;
                                lca_dy = lca * dy_opt + ois_dy;
                                lca_dx = lca * dx_opt + ois_dx;
                            }
                            ax = static_cast<float>(xd) - fx_v - lca_dx;
                            ay = static_cast<float>(yd) - fy_v - lca_dy;
                        }
                        if (!is_static_zero && mw_h) {
                            const float xh = (ax + 0.5f) * 0.5f - 0.5f;
                            const float yh = (ay + 0.5f) * 0.5f - 0.5f;
                            w = heraw_motion_surface::detail::sample_clamped(mw_h, Hh, Wh, xh, yh);
                        }
                    }
                    if (w <= 0.05f) continue;
                    const float xx = ax - static_cast<float>(tile_x0);
                    const float yy = ay - static_cast<float>(tile_y0);
                    if (xx >= -0.25f && yy >= -0.25f &&
                        xx <= static_cast<float>(tw) - 0.5005f && yy <= static_cast<float>(th) - 0.5005f) {
                        emit(color,xx,yy,w,rv);
                    }
                }
            }
        }
    }
}

// Fitting on immutable RAW is independent of the manifold row team.
inline uint64_t surface_cpu_ns(){timespec t{};clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);
    return uint64_t(t.tv_sec)*1000000000ULL+uint64_t(t.tv_nsec);}
inline thread_local std::atomic<uint64_t>* cpu_ledger=nullptr;
struct CpuScope{std::atomic<uint64_t>* prev;CpuScope(std::atomic<uint64_t>* p):prev(cpu_ledger){cpu_ledger=p;}~CpuScope(){cpu_ledger=prev;}};
template<class F> void field_rows(int n,int nt,F&& fn,int floor) {
    nt=std::min(std::max(1,nt),std::max(1,n/std::max(1,floor)));
    if(nt==1){fn(0,n);return;}
    std::vector<hqp::Joining> workers;
    for(int i=1;i<nt;++i)workers.emplace_back([&,i,cpu=cpu_ledger]{const auto t=cpu?surface_cpu_ns():0;
        fn(int(int64_t(n)*i/nt),int(int64_t(n)*(i+1)/nt));if(cpu)cpu->fetch_add(surface_cpu_ns()-t,std::memory_order_relaxed);});
    fn(0,n/nt);
}
struct FittedField {std::vector<std::vector<std::array<Patch,3>>> tiles;std::vector<std::array<int,4>> spans;};
struct Stats { size_t changed=0; double sq=0.; };

template<class Noise>
Stats refine(float* im,int H,int W,int sc,int core0,int core1,const uint8_t cfa[6][6],
             const heraw_core::Frames& raw,const heraw_core::Frames& fy,const heraw_core::Frames& fx,
             const heraw_core::Frames& mw,const std::vector<uint8_t>& dup,const Noise& noise,
             const uint8_t* censored,const float* lca,const std::vector<float>& ois,float cy,float cx,float inv_r,int threads, FittedField* fit_out=nullptr,FittedField* fit_in=nullptr) {
    Stats total;
    if((!im && !fit_out) || H<16 || W<16 || core1<=core0)return total;
    std::vector<size_t> ids;
    for(size_t k=0;k<raw.size();++k) {
        if(raw[k].size()!=size_t(H)*W || (k<dup.size() && dup[k]))continue;
        if(k && (k>=fy.size() || k>=fx.size() || k>=mw.size() || fy[k].size()!=size_t(H/2)*(W/2) ||
            fx[k].size()!=fy[k].size() || mw[k].size()!=fy[k].size()))continue;
        ids.push_back(k);
    }
    if(ids.size()<3 || ids[0]!=0)return total;
    struct TapList{unsigned n=0;int o[25]{};};
    std::array<std::array<TapList,4>,36> anchor_taps{};
    for(int y=0;y<6;++y)for(int x=0;x<6;++x)for(int j=-2;j<=2;++j)for(int i=-2;i<=2;++i){
        const int c=cfa[(y+j+6)%6][(x+i+6)%6];
        auto& t=anchor_taps[6*y+x][c];t.o[t.n++]=j*W+i;
        if(c==cfa[y][x] && (i || j)){auto& e=anchor_taps[6*y+x][3];e.o[e.n++]=j*W+i;}
    }
    const bool acc=fit_out && size_t(H)*W>=4000000;
    std::atomic<uint64_t> extra_cpu{0};CpuScope scope_cpu(acc?&extra_cpu:nullptr);
    const auto cpu_start=acc?surface_cpu_ns():0;auto fit_start=std::chrono::steady_clock::now();
    std::atomic<int> next_tile{0};
    struct Span { int y,x,ey,ex; };
    std::vector<Span> blocks;
    // Certify that the donor rectangles of the original tiles contain the
    // entire support of each fit. Use a wider execution tile only on that domain.
    double motion=0.,spread=0.,opt=0.;int merged=0;
    bool finite_domain=false;std::vector<std::array<float,4>> motion_limits(raw.size());

    if(fit_in){blocks.reserve(fit_in->spans.size());for(auto& t:fit_in->spans)blocks.push_back({t[0],t[1],t[2],t[3]});}
    else {
    bool merge=(core0==0 && core1==H && W>=9*tile && H>=9*tile && std::max(W,H)<(1<<21));
    const bool old_merge=merge;
    bool survey=fit_out && core0==0 && core1==H && W>=2*tile && H>=2*tile && std::max(W,H)<(1<<20);
    merge|=survey;
    if(merge){
        for(size_t n:ids)if(n){
            for(const auto* arr:{&fy[n],&fx[n]}){
                float lo=std::numeric_limits<float>::infinity(),hi=-lo;
                for(float z:*arr){if(!std::isfinite(z)){merge=false;break;}lo=std::min(z,lo);hi=std::max(z,hi);}
                const int d=arr==&fy[n]?0:2;motion_limits[n][d]=2.f*lo;motion_limits[n][d+1]=2.f*hi;
                spread=std::max(spread,2.*(hi-lo));motion=std::max(motion,2.*std::max(std::abs(lo),std::abs(hi)));
            }
        }
        const double dim=std::max({std::abs(double(cy)),std::abs(H-double(cy)),std::abs(double(cx)),std::abs(W-double(cx))});
        double omax=0.;for(float a:ois){merge &= std::isfinite(a);omax=std::max(omax,std::fabs(double(a)));}
        if(lca)for(int k=0;k<4;++k)merge&=std::isfinite(lca[k]);
        merge&=std::isfinite(cy) && std::isfinite(cx) && std::isfinite(inv_r);
        // The coordinate map has exactly two original fixed-point iterations.
        for(int it=0;it<2;++it){
            const double bound=it?dim+motion+opt+1.:dim+1.;
            const double r2=2.*std::pow(bound*double(inv_r),2);
            double k=0.;if(lca && inv_r>0.)
                for(int c:{0,2})k=std::max(k,std::abs(double(lca[c]))+std::abs(double(lca[c+1]))*r2);
            opt=omax+k*bound;
        }
        // Original donor rectangle pads by 4/5 native units, then parity
        // division may cost one. This strict bound retains an extra unit.
        merge=merge && std::isfinite(spread+opt+motion) && motion<32768. && spread+2*opt<256.;
    }
    // One spatial range index for all certificates. Cover the enlarged rectangle
    // from outside and the original rectangle from inside: failure to tighten
    // the bound can only retain an old tile.
    finite_domain=merge&&survey;merge&=old_merge;
    constexpr int cell_side=16;
    const int cols=(W/2+cell_side-1)/cell_side,rows=(H/2+cell_side-1)/cell_side;
    struct Bounds {float lo[2]={INFINITY,INFINITY},hi[2]={-INFINITY,-INFINITY};};
    std::vector<std::vector<Bounds>> grid;
    if(merge && spread+opt>=2.){
        grid.resize(raw.size());
        for(size_t n:ids)if(n){
            auto& g=grid[n];g.resize(size_t(cols)*rows);
            field_rows(rows,threads,[&](int r0,int r1){
                for(int r=r0;r<r1;++r)for(int c=0;c<cols;++c){
                    Bounds z;
                    for(int y=r*cell_side;y<std::min(H/2,(r+1)*cell_side);++y)
                        for(int x=c*cell_side;x<std::min(W/2,(c+1)*cell_side);++x){
                            const size_t i=size_t(y)*(W/2)+x;const float f[2]={2.f*fy[n][i],2.f*fx[n][i]};
                            for(int k=0;k<2;++k){z.lo[k]=std::min(z.lo[k],f[k]);z.hi[k]=std::max(z.hi[k],f[k]);}
                        }
                    g[size_t(r)*cols+c]=z;
                }
            },1);
        }
    }
    auto complete_box=[&](int by,int bx,int ey,int ex) {
        if(spread+opt<2.) return true;
        const int iy=by/pitch,ix=bx/pitch,J=(ey+pitch-1)/pitch-iy+1,I=(ex+pitch-1)/pitch-ix+1;
        const int a[2]={std::max(0,(iy-1)*pitch-1),std::max(0,(ix-1)*pitch-1)};
        const int b[2]={std::min(H,(iy+J)*pitch+2),std::min(W,(ix+I)*pitch+2)};
        const int h2=H/2,w2=W/2;
        const int x0=std::clamp(a[1]/2,0,w2-1),x1=std::clamp(b[1]/2,x0+1,w2);
        const int y0=std::clamp(a[0]/2,0,h2-1),y1=std::clamp(b[0]/2,y0+1,h2);
        const int extra=4+int(std::ceil((spread+2.*opt)*.5));
        const int ey0=std::max(0,y0-extra),ey1=std::min(h2,y1+extra);
        const int ex0=std::max(0,x0-extra),ex1=std::min(w2,x1+extra);
        for(size_t n:ids)if(n){
            float in_lo[2]={INFINITY,INFINITY},in_hi[2]={-INFINITY,-INFINITY};
            float out_lo[2]={INFINITY,INFINITY},out_hi[2]={-INFINITY,-INFINITY};
            for(int y=ey0/cell_side;y<(ey1+cell_side-1)/cell_side;++y){
                for(int x=ex0/cell_side;x<(ex1+cell_side-1)/cell_side;++x){
                    const auto& f=grid[n][size_t(y)*cols+x];
                    for(int c=0;c<2;++c){
                        out_lo[c]=std::min(out_lo[c],f.lo[c]);out_hi[c]=std::max(out_hi[c],f.hi[c]);
                        if(y*cell_side>=y0 && (y+1)*cell_side<=y1 && x*cell_side>=x0 && (x+1)*cell_side<=x1){
                            in_lo[c]=std::min(in_lo[c],f.lo[c]);in_hi[c]=std::max(in_hi[c],f.hi[c]);
                        }
                    }
                }
            }
            for(int c=0;c<2;++c)if(double(in_lo[c])-out_lo[c]+opt>=2. ||
                                       double(out_hi[c])-in_hi[c]+opt>=2.)return false;
        }
        return true;
    };
    const int group=merge?3:1;
    for(int y=core0;y<core1;y+=group*tile)for(int x=0;x<W;x+=group*tile){
        const int ey=std::min(core1,y+group*tile),ex=std::min(W,x+group*tile);
        bool cert=merge && x>=2*tile && y>=2*tile && ex+2*tile<W && ey+2*tile<H && complete_box(y,x,ey,ex);
        for(int by=y;cert && by<ey;by+=tile)for(int bx=x;cert && bx<ex;bx+=tile)
            cert=complete_box(by,bx,std::min(ey,by+tile),std::min(ex,bx+tile));
        if(cert){
            blocks.push_back({y,x,ey,ex});
            ++merged;
        }else{
            for(int by=y;by<ey;by+=tile)for(int bx=x;bx<ex;bx+=tile)
                blocks.push_back({by,bx,std::min(ey,by+tile),std::min(ex,bx+tile)});
        }
    }
    if(fit_out)for(auto& t:blocks)fit_out->spans.push_back({t.y,t.x,t.ey,t.ex});
    }
    struct Physical {Span span;std::vector<int> children;std::vector<DonorRange> sources;};
    std::vector<Span> originals;std::vector<Physical> physical;
    if(finite_domain && fit_out && blocks.size()>1){
        originals=std::move(blocks);
        auto target=[&](const Span& q){
            const int iy=q.y/pitch,ix=q.x/pitch;
            return Span{std::max(0,(iy-1)*pitch-1),std::max(0,(ix-1)*pitch-1),
                std::min(H,((q.ey+pitch-1)/pitch+1)*pitch+2),std::min(W,((q.ex+pitch-1)/pitch+1)*pitch+2)};
        };
        constexpr int side_y=3*tile,side_x=6*tile;
        const int rows=(H+side_y-1)/side_y,cols=(W+side_x-1)/side_x;
        std::vector<std::vector<int>> parts(size_t(rows)*cols);
        for(int i=0;i<int(originals.size());i++)parts[size_t(originals[i].y/side_y)*cols+originals[i].x/side_x].push_back(i);
        std::vector<std::vector<Physical>> work(parts.size());
        std::atomic<int> proved{},rejected{};
        field_rows(int(parts.size()),threads,[&](int p0,int p1){
            for(int bi=p0;bi<p1;bi++){
                const auto& members=parts[bi];auto& out=work[bi];std::vector<int> safe;
                std::vector<DonorRange> union_box(raw.size(),{H/2,W/2,0,0});
                std::vector<DonorRange> boxes(raw.size());Span bin{H,W,0,0};
                for(int i:members){const auto& q=originals[i];bin.y=std::min(bin.y,q.y);bin.x=std::min(bin.x,q.x);
                    bin.ey=std::max(bin.ey,q.ey);bin.ex=std::max(bin.ex,q.ex);}
                const auto enclosing=target(bin);
                auto last_site=[](int start,int end){
                    double limit=double(start)+double(float(end-start)-.5005f);float site=float(limit);
                    return double(site)>limit?std::nextafter(site,-std::numeric_limits<float>::infinity()):site;
                };

                auto single=[&](int i){out.push_back({originals[i],{i},{}});};
                for(int i:members){
                    const auto& q=originals[i];const auto a=target(q);
                    // An old and a larger tile touching the same physical
                    // edge may have rounded the final half-pixel cut differently.
                    if(members.size()==1 || (a.ey==H && last_site(a.y,H)!=last_site(enclosing.y,H)) ||
                       (a.ex==W && last_site(a.x,W)!=last_site(enclosing.x,W))){single(i);continue;}
                    const int lsy=(q.y/pitch-1)*pitch,lsx=(q.x/pitch-1)*pitch;
                    const int hey=((q.ey+pitch-1)/pitch+1)*pitch,hex=((q.ex+pitch-1)/pitch+1)*pitch;
                    bool cert=true;
                    for(size_t n:ids){
                        const bool has=(lca && inv_r>0.f)||ois.size()>=4*(n+1);
                        auto b=source_range(H/2,W/2,a.y,a.x,a.ey-a.y,a.ex-a.x,!n,n?fy[n].data():nullptr,n?fx[n].data():nullptr,
                            has,int(n),lca,&ois,cy,cx,inv_r);boxes[n]=b;
                        // For source s and landing u, s=u+flow+optics at the
                        // last interpolation. opt bounds both fixed-point
                        // iterations; four pixels cover all FLOAT rounding at
                        // these supported dimensions. Ranges are half-grid.
                        const auto& v=motion_limits[n];const double extra=opt+4.;
                        int ylo=std::max(0,int(std::floor((lsy+double(v[0])-extra)*.5)));
                        int yhi=std::min(H/2,int(std::ceil((hey+double(v[1])+extra)*.5))+1);
                        int xlo=std::max(0,int(std::floor((lsx+double(v[2])-extra)*.5)));
                        int xhi=std::min(W/2,int(std::ceil((hex+double(v[3])+extra)*.5))+1);
                        auto inspect=[&](int y0,int x0,int y1,int x1){
                            if(!cert||y0>=y1||x0>=x1)return;
                            DonorRange cut{y0,x0,y1,x1};
                            auto hit=[&](int,float x,float y,float w,float){
                                const float yy=y+float(a.y),xx=x+float(a.x);
                                if(w>.2f && yy>=lsy&&yy<hey&&xx>=lsx&&xx<hex)cert=false;};
                            float cap=noise.frame_saturation_levels?noise.frame_saturation_levels[n]:.985f;
                            visit_native(raw[n].data(),H,W,cfa,n?fy[n].data():nullptr,n?fx[n].data():nullptr,n?mw[n].data():nullptr,
                                !n,a.y,a.x,a.ey-a.y,a.ex-a.x,int(n),cap,hit,lca,&ois,cy,cx,inv_r,&cut);
                        };
                        inspect(ylo,xlo,std::min(yhi,b.y0),xhi);inspect(std::max(ylo,b.y1),xlo,yhi,xhi);
                        const int ay=std::max(ylo,b.y0),ey=std::min(yhi,b.y1);
                        inspect(ay,xlo,ey,std::min(xhi,b.x0));inspect(ay,std::max(xlo,b.x1),ey,xhi);
                        if(!cert)break;
                    }
                    if(!cert){single(i);++rejected;continue;}
                    safe.push_back(i);
                    for(size_t n:ids){auto& v=union_box[n];const auto& b=boxes[n];
                        v.y0=std::min(v.y0,b.y0);v.x0=std::min(v.x0,b.x0);v.y1=std::max(v.y1,b.y1);v.x1=std::max(v.x1,b.x1);}
                }
                if(safe.size()==1)single(safe[0]);
                else if(!safe.empty()){proved+=int(safe.size());out.push_back({bin,std::move(safe),std::move(union_box)});}
            }
        },1);
        for(auto& part:work)for(auto& v:part){blocks.push_back(v.span);physical.push_back(std::move(v));}
        if(std::getenv("HQ_FIT_PROFILE")||size_t(H)*W>4000000)std::fprintf(stderr,"[FieldOwner] logical=%zu physical=%zu shared=%d rejected=%d\n",originals.size(),blocks.size(),proved.load(),rejected.load());
    }

    const int T=int(blocks.size());
    if(size_t(H)*W>4000000)std::fprintf(stderr,"[FieldWork] tasks=%d merged=%d spread=%.4f optical=%.4f\n",T,merged,spread,opt);

    if(fit_out)fit_out->tiles.resize(physical.empty()?size_t(T):originals.size());
    std::vector<Stats> stats(T);
    field_rows(T,threads,[&](int t0,int t1) {
        (void)t0;(void)t1;
        for(int tt;(tt=next_tile.fetch_add(1,std::memory_order_relaxed))<T;) {
            const auto [by,bx,ey,ex]=blocks[tt];
            const int iy=by/pitch,ix=bx/pitch,J=(ey+pitch-1)/pitch-iy+1,I=(ex+pitch-1)/pitch-ix+1;
            const int y0=std::max(0,(iy-1)*pitch-1),x0=std::max(0,(ix-1)*pitch-1);
            const int y1=std::min(H,(iy+J)*pitch+2),x1=std::min(W,(ix+I)*pitch+2);
            std::vector<std::array<Patch,3>> patches;
            if(fit_in) patches=std::move(fit_in->tiles[tt]);
            else {
            std::vector<std::array<std::array<Moments,3>,3>> cells(size_t(J)*I);
            patches.resize(cells.size());
            bool paired=ids.size()>=3 && x0>=0 && y0>=0 && std::max(W,H)<(1<<22) &&
                (!lca||std::all_of(lca,lca+4,[](float v){return v==0.f;})) &&
                std::all_of(ois.begin(),ois.end(),[](float v){return v==0.f;});
            if(paired){
                const int lx=std::max(0,x0/2-4),rx=std::min(W/2,(x1+1)/2+4),ly=std::max(0,y0/2-4),ry=std::min(H/2,(y1+1)/2+4);
                for(size_t n:ids)if(n&&paired){
                    uint32_t bits=0;for(int y=ly;y<ry&&!bits;y++){uint32_t v=0;const size_t z=size_t(y)*(W/2);
                        for(int x=lx;x<rx;x++)v|=std::bit_cast<uint32_t>(fy[n][z+x])|std::bit_cast<uint32_t>(fx[n][z+x]);
                        bits=v<<1;}
                    paired=bits==0;
                }
            }

#ifdef HQ_CROSS_POWER
            const int soy=y0/2,sox=x0/2,sh=(y1+1)/2-soy,sw=(x1+1)/2-sox;
            Subgrid residuals(paired?0:size_t(sh)*sw);
#endif
            // All donors in this tile ask about the same mutually exclusive
            // CFA colours in the anchor. Accumulate each in ORIGINAL row-major
            // order, including the repeated edge coordinates after clamping.
            // Keep a separate ordered sum excluding all occurrences of (x,y).
            struct AnchorMeans {
                float rgb[3];
                float without_center;
            };
            const int aw=x1-x0, ah=y1-y0;
            std::vector<AnchorMeans> anchor_means(size_t(aw)*ah);
            bool bayer=true;for(int y=0;y<6;y++)for(int x=0;x<6;x++)bayer&=cfa[y][x]==cfa[y&1][x&1];
            for(int ay=y0;ay<y1;++ay) {
                for(int ax=x0;ax<x1;++ax) {
#if defined(__aarch64__) && defined(__ARM_NEON)
                    if(bayer&&ax>=2&&ay>=2&&ay+2<H&&ax+7<x1&&ax+9<W){
                        const float* p=raw[0].data()+size_t(ay)*W+ax;
                        auto* dest=anchor_means.data()+size_t(ay-y0)*aw+ax-x0;
                        for(int par=0;par<2;par++){
                            const auto& set=anchor_taps[ay%6*6+(ax+par)%6];
                            for(int c=0;c<4;c++){
                                const auto& taps=set[c];float64x2_t a{},b{};
                                for(unsigned k=0;k<taps.n;k++){auto v=vld2q_f32(p+taps.o[k]).val[par];
                                    a+=vcvt_f64_f32(vget_low_f32(v));b+=vcvt_high_f64_f32(v);}
                                auto x=taps.n?vcvt_f32_f64(a/double(taps.n)):vdup_n_f32(0.f);
                                auto y=taps.n?vcvt_f32_f64(b/double(taps.n)):vdup_n_f32(0.f);auto out=vcombine_f32(x,y);
                                for(int l=0;l<4;l++){auto& z=dest[2*l+par];if(c==3)z.without_center=out[l];else z.rgb[c]=out[l];}
                            }
                        }
                        ax+=7;continue;
                    }
#endif
                    if(ax>=2 && ay>=2 && ax+2<W && ay+2<H){
                        const auto& group=anchor_taps[(ay%6)*6+ax%6];
                        const float* center=raw[0].data()+size_t(ay)*W+ax;
                        auto& a=anchor_means[size_t(ay-y0)*aw+ax-x0];
                        for(int c=0;c<3;++c){
                            double sum=0.;int n=group[c].n;
                            for(int d=0;d<n;++d)sum+=center[group[c].o[d]];
                            a.rgb[c]=n?float(sum/double(n)):0.f;
                        }
                        double excl=0.;int en=group[3].n;
                        for(int d=0;d<en;++d)excl+=center[group[3].o[d]];
                        a.without_center=en?float(excl/double(en)):0.f;
                        continue;
                    }
                    const unsigned center_c=cfa[ay%6][ax%6];
                    double sums[3]{}, excl=0.;
                    int counts[3]{}, excn=0;
                    for(int j=-2;j<=2;++j) {
                        const int gy=std::clamp(ay+j,0,H-1);
                        const auto* colors=cfa[gy%6];
                        const float* row=raw[0].data()+size_t(gy)*W;
                        for(int i=-2;i<=2;++i){
                            const int gx=std::clamp(ax+i,0,W-1);
                            const unsigned c=colors[gx%6];
                            const double v=row[gx];
                            sums[c]+=v; ++counts[c];
                            if(c==center_c && (gy!=ay || gx!=ax)) { excl+=v; ++excn; }
                        }
                    }
                    auto& a=anchor_means[size_t(ay-y0)*aw+ax-x0];
                    for(int c=0;c<3;++c)a.rgb[c]=counts[c]?float(sums[c]/double(counts[c])):0.f;
                    a.without_center=excn?float(excl/double(excn)):0.f;
                }
            }

            struct StaticCal {float var; double guard;};
            std::vector<StaticCal> cal;
            bool common=paired;
            for(size_t k=1;k<ids.size()&&common;k++){
                const size_t n=ids[k],r=ids[1];
                if(noise.frame_read_variances&&noise.frame_read_variances[n]!=noise.frame_read_variances[r])common=false;
                if(noise.frame_shot_coefficients&&noise.frame_shot_coefficients[n]!=noise.frame_shot_coefficients[r])common=false;
            }
            if(common){
                cal.resize(size_t(aw)*ah);
                for(int yy=y0;yy<y1;yy++)for(int xx=x0;xx<x1;xx++){
                    const size_t off=size_t(yy-y0)*aw+xx-x0;const int c=cfa[yy&1][xx&1];
                    const float var=noise.frame_variance(ids[1],anchor_means[off].rgb[c]);
                    cal[off]={var,2.*std::sqrt(double(var))};
                }
            }
#ifdef HQ_CROSS_POWER
            StaticSubcells fractional;
            if(paired)fractional.init(size_t(sh)*sw,cfa);
#endif
            std::vector<std::array<NodeDuo,3>> duo;
            if(paired)duo.resize(cells.size());
            for(size_t k=0;k<ids.size();++k){
                if(paired&&k>0){
                    if(!(k&1))continue;
                    const size_t n0=ids[k],n1=k+1<ids.size()?ids[k+1]:0;
                    const double sat[2]={noise.frame_saturation_levels?noise.frame_saturation_levels[n0]:.985f,
                        noise.frame_saturation_levels?noise.frame_saturation_levels[n1]:.985f};
                    StaticPacket pack;
                    for(int j=0;j<2;++j)for(int i=0;i<2;++i){
                        int c=cfa[j][i];
                        std::vector<std::array<float,2>> wrow(size_t(aw/2)+1);
                        for(int yy=y0+((j-y0)&1);yy<y1&&yy<2*(H/2);yy+=2){
                            const int xx0=x0+((i-x0)&1),end=std::min(x1,2*(W/2));
                            for(int u=0;u<2;u++){
                                const size_t n=u?n1:n0;if(!n)continue;
                                const auto* wp=mw[n].data();const int hh=H/2,hw=W/2;
                                int xx=xx0;const float yh=(float(yy)+.5f)*.5f-.5f;
                                for(;xx<end && xx<2;xx+=2)wrow[(xx-xx0)/2][u]=heraw_motion_surface::detail::sample_clamped(wp,hh,hw,(float(xx)+.5f)*.5f-.5f,yh);
#if defined(__aarch64__) && defined(__ARM_NEON)
                                const float yc=std::clamp(yh,0.f,float(hh-1));
                                const int ry=int(yc);const float wy=yc-float(ry);
                                const float* r0=wp+size_t(ry)*hw,*r1=wp+size_t(std::min(ry+1,hh-1))*hw;
                                for(;xx+6<end && (xx-1)/2+4<hw;xx+=8){
                                    const int bx=(xx-1)/2;
                                    const float wx=(i?.25f:.75f);
                                    auto a=vld1q_f32(r0+bx),b=vld1q_f32(r0+bx+1),v=vld1q_f32(r1+bx),d=vld1q_f32(r1+bx+1);
                                    auto g=vfmaq_n_f32(wy*vfmaq_n_f32(v,d-v,wx),vfmaq_n_f32(a,b-a,wx),1.f-wy);
                                    for(int l=0;l<4;l++)wrow[(xx-xx0)/2+l][u]=g[l];
                                }
#endif
                                for(;xx<end;xx+=2)wrow[(xx-xx0)/2][u]=heraw_motion_surface::detail::sample_clamped(wp,hh,hw,(float(xx)+.5f)*.5f-.5f,yh);
                            }
                            for(int xx=x0+((i-x0)&1);xx<x1&&xx<2*(W/2);xx+=2){
                                const size_t site=size_t(yy)*W+xx;const auto &am=anchor_means[size_t(yy-y0)*aw+xx-x0];const float gv=am.rgb[c];
                                double wt[2]{},rv[2]={1.,1.},z[2]{};
                                size_t nn[2]={n0,n1};
                                for(int u=0;u<2;++u){const size_t n=nn[u];if(!n)continue;
                                    const float val=raw[n][site];if(!std::isfinite(val)||val>=sat[u])continue;
                                    const float obw=wrow[(xx-xx0)/2][u];
                                    if(!(obw>.20f))continue;
                                    const size_t off=size_t(yy-y0)*aw+xx-x0;
                                    const double var=common?cal[off].var:noise.frame_variance(n,gv);
                                    if(val>=sat[u]-(common?cal[off].guard:2.*std::sqrt(var)))continue;
                                    wt[u]=obw;rv[u]=var;z[u]=val;
#ifdef HQ_CROSS_POWER
                                    fractional.add(c,2*j+i,u,size_t(yy/2-soy)*sw+xx/2-sox,val,obw/var);
#endif
                                }
                                if(wt[0]==0.&&wt[1]==0.)continue;
                                const int a=yy/pitch-iy,b=xx/pitch-ix;
                                if(a>=-1 && b>=-1 && a<J && b<I){
                                    NodeDuo* dst[4];for(int j0=0;j0<2;j0++)for(int i0=0;i0<2;i0++){int gy=a+j0,gx=b+i0;
                                        dst[2*j0+i0]=gy>=0&&gy<J&&gx>=0&&gx<I?&duo[size_t(gy)*I+gx][c]:nullptr;}
                                    pack.add(dst,xx%pitch,yy%pitch,NodeDuo::pair(z[0],z[1]),NodeDuo::pair(wt[0],wt[1]),NodeDuo::pair(rv[0],rv[1]));
                                }
                            }
                        }
                    }
                    pack.flush();
                    continue;
                }

                const size_t n=ids[k];const bool anchor=!n;
                const int fold=k ? int((k-1)%2) : 2;
                const float sat=noise.frame_saturation_levels?noise.frame_saturation_levels[n]:.985f;
                if(!(sat>0))continue;
                OrderedJetRun jet;
                auto accumulate=[&](int color,float obx,float oby,float obw,float obz){
                    if(!(obw>.20f))return;
                    const double x=(x0+obx)/pitch,y=(y0+oby)/pitch,z=obz;
                    if(!std::isfinite(x+y+z))return;
                    // Use a same-colour local predictor for variance, not the
                    // actual raw sample; intensity-dependent precisions bias dark
                    // values down. The anchor coordinate is clamped to active data.
                    const int xx=std::clamp(int(std::nearbyint(x*pitch)),0,W-1),
                              yy=std::clamp(int(std::nearbyint(y*pitch)),0,H-1);
                    const auto& am=anchor_means[size_t(yy-y0)*aw+xx-x0];
                    const float gv=(anchor && int(cfa[yy%6][xx%6])==color)?am.without_center:am.rgb[color];
                    const double var=noise.frame_variance(n,gv);
                    if(z>=sat-2.*std::sqrt(var))return;
#ifdef HQ_CROSS_POWER
                    if(!anchor){
                        const int v=int(std::floor(y*pitch/2.)),u=int(std::floor(x*pitch/2.));
                        if(v>=soy && u>=sox && v<soy+sh && u<sox+sw){
                            const double dx=x-(u+.5)*2./pitch,dy=y-(v+.5)*2./pitch;
                            residuals.lanes[color][fold][size_t(v-soy)*sw+u-sox].add(dx,dy,z,obw/var);
                        }
                    }
#endif
                    const int a=int(std::floor(y)),b=int(std::floor(x));
                    const int yy_cell=a-iy,xx_cell=b-ix;
                    if(yy_cell>=0&&xx_cell>=0&&yy_cell+1<J&&xx_cell+1<I){
                        const size_t o=size_t(yy_cell)*I+xx_cell;
                        jet.add(&cells[o][color][fold],&cells[o+1][color][fold],
                                &cells[o+I][color][fold],&cells[o+I+1][color][fold],x-b,y-a,z,obw,var);
                        return;
                    }
                    if(yy_cell< -1||xx_cell< -1||yy_cell>=J||xx_cell>=I)return;
                    auto at=[&](int y,int x)->Moments*{
                        return y>=0&&x>=0&&y<J&&x<I?&cells[size_t(y)*I+x][color][fold]:nullptr;
                    };
                    jet.add(at(yy_cell,xx_cell),at(yy_cell,xx_cell+1),at(yy_cell+1,xx_cell),at(yy_cell+1,xx_cell+1),
                        x-b,y-a,z,obw,var);
                };
                visit_native(raw[n].data(),H,W,cfa,anchor?nullptr:fy[n].data(),
                    anchor?nullptr:fx[n].data(),anchor?nullptr:mw[n].data(),anchor,y0,x0,y1-y0,x1-x0,int(n),
                    sat,accumulate,lca,&ois,cy,cx,inv_r,
                    physical.empty()||physical[tt].sources.empty()?nullptr:&physical[tt].sources[n]);
                jet.flush();
            }
#ifdef HQ_CROSS_POWER
            if(paired)fractional.finish();
            else for(auto& c:residuals.lanes)for(size_t i=0;i<c[0].size();i++){
                auto& a=c[0][i];auto& b=c[1][i];
                if(a.m<=0.||b.m<=0.){a.m=0.;continue;}
                const double root=std::sqrt(a.m*b.m);a.normalize();b.normalize();b.m=root;
            }
#endif
            for(size_t i=0;i<cells.size();++i)for(int c=0;c<3;++c){
                if(paired)duo[i][c].store(cells[i][c][0],cells[i][c][1]);
                auto& p=patches[i][c];p=field(cells[i][c],int(ids.size()));
#ifdef HQ_CROSS_POWER
                if(p.trust>0.)p.trust*=paired?stationary_trust(fractional,sh,sw,soy,sox,iy+int(i)/I,ix+int(i)%I,c,p):subcell_trust(residuals,sh,sw,soy,sox,iy+int(i)/I,ix+int(i)%I,c,p);
#endif
            }
            if(fit_out){
                if(physical.empty())fit_out->tiles[tt]=std::move(patches);
                else if(physical[tt].children.size()==1)fit_out->tiles[physical[tt].children[0]]=std::move(patches);
                else for(int idx:physical[tt].children){
                    const auto& q=originals[idx];auto& o=fit_out->tiles[idx];
                    const int jy=q.y/pitch,jx=q.x/pitch,jh=(q.ey+pitch-1)/pitch-jy+1,jw=(q.ex+pitch-1)/pitch-jx+1;
                    o.resize(size_t(jh)*jw);
                    for(int y=0;y<jh;y++)std::copy_n(patches.data()+size_t(y+jy-iy)*I+jx-ix,jw,o.data()+size_t(y)*jw);
                }
                continue;
            }
            }
            for(int y=by*sc;y<ey*sc;++y)for(int x=bx*sc;x<ex*sc;++x) {
                const int a=y/(pitch*sc),b=x/(pitch*sc);const double ry=double(y)/(pitch*sc),rx=double(x)/(pitch*sc);
                const auto pos=size_t(y)*(W*sc)+x;
                for(int c=0;c<3;++c) {
                    const float before=im[3*pos+c];
                    const float sat=noise.frame_saturation_levels?noise.frame_saturation_levels[0]:.985f;
                    if((censored && (censored[pos]&(1u<<c))) || before>=sat-2.*std::sqrt(noise.frame_variance(0,before)))continue;
                    double delta=0.;
                    for(int j=0;j<2;++j)for(int i=0;i<2;++i){
                        const auto& p=patches[size_t(a+j-iy)*I+b+i-ix][c];
                        if(!(p.trust>0.))continue;
                        const double v=ry-(a+j),u=rx-(b+i),w=(1.-std::abs(v))*(1.-std::abs(u));
                        double z=dot(p.coef,basis(u,v));
                        // Mean of size-1/2 box relative to a size-1 box of x²
                        // is (1/4 - 1)/12 = -1/16 in native pixel units.
                        if(sc==2)z-=(p.coef[3]+p.coef[5])/(16.*pitch*pitch);
                        const double d=z-before;
#ifdef HQ_UNGATED_FIELD
                        const double gain=1.;
#else
                        // Preserve a point/filament which a spatially broad test
                        // could miss. A two-sigma detector-mean residual still
                        // gets half power in this bounded-influence update.
                        const double t=d*d*p.ne/(4.*p.var);
                        const double gain=p.trust/(1.+t*t);
#endif
                        delta+=w*gain*d;
                    }
                    float& out=im[3*pos+c];out+=float(delta);
                    if(out!=before){++stats[tt].changed;stats[tt].sq+=double(out-before)*(out-before);}
                }
            }
        }
    },1);
    for(auto& v:stats){total.changed+=v.changed;total.sq+=v.sq;}
    if(acc)std::fprintf(stderr,"[SurfaceStats] wall=%.6f cpu=%.6f workers=%d\n",
        std::chrono::duration<double>(std::chrono::steady_clock::now()-fit_start).count(),
        1e-9*double(extra_cpu.load()+surface_cpu_ns()-cpu_start),threads);
    return total;
}

} // namespace native_field
