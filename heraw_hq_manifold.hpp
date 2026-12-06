#pragma once
#include <future>
#include <memory>
#include <bit>
#include <condition_variable>
#include <mutex>
#include <functional>
extern "C" bool niji_mf_mixed_search(const float*,const float*,int,int,const int[2],const float*const[9],const int[9],const float*,int,float*,float*,float*,uint8_t*,const void*,size_t,const void*,size_t);
extern "C" bool niji_mf_phase_search(const float*,const float*,int,int,const int[2],const float*const[9],const int[9],const float*,int,float*,float*,float*,uint8_t*);
extern "C" bool photon_qrows_search(const void*,const size_t*,const void*,const size_t*,int,int,const float*const[9],const int[9],const float*,int,float*,float*,float*,uint8_t*);
extern "C" bool niji_mf_search_loop(const float*,const float*,int,int,const float* const [9],const int[9],
                                             const float*,int,float*,float*,float*,uint8_t*);
extern "C" bool niji_mf_poly(const float*,float*,int,int,int,int,const float*,const float*,const float*);
extern "C" bool niji_mf_q4(const float*,int,int,const float* const [3],const int[3],float*,float*);
extern "C" bool niji_mf_gauss(const float*,float*,int,int,int,int,const float*);

#include <cstdio>
#include <atomic>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#include "nj_native_colour.hpp"

namespace heraw_hq_manifold {

struct ManifoldScaleInfo {
    float radius = 0.0f;
    std::array<float, 3> ratio{0.0f, 0.0f, 0.0f};
    float mean_purity = 0.0f;
    std::array<float, 3> mean_gain{0.0f, 0.0f, 0.0f};
};

struct ManifoldStats {
    bool applied = false;
    int scale = 1;
    std::array<ManifoldScaleInfo, 3> scales{};
    std::array<double, 3> rms_removed{0.0, 0.0, 0.0};
    std::array<double, 3> mean_drift{0.0, 0.0, 0.0};
};

struct RawRbSample {
    float rx = 0.0f;
    float ry = 0.0f;
    float val = 0.0f;
    float wt = 0.0f;
};

struct RawRbSubgridBank {
    static constexpr int kQ = 4;
    static constexpr int kTile = 16;

    int H1 = 0;
    int W1 = 0;
    int Hq = 0;
    int Wq = 0;
    int nt_y = 0;
    int nt_x = 0;
    std::array<int, 2> fold_frame_counts{0, 0};

    // Q = 4 (0.25-px) subgrid: [half in {0,1}][Hq * Wq * 3]
    std::array<std::vector<float>, 2> signal;
    std::array<std::vector<float>, 2> mass;
    struct RawCell { uint32_t x; float mass, signal; };
    struct RowList { std::vector<size_t> offsets; std::vector<RawCell> cells; };
    std::array<std::array<RowList,2>,2> rb_rows; // indexed by fold, R/B; actual Q4 cells in row order
    bool packed=false;
    bool slabbed=false;
    std::array<RowList,2> green_rows;

    void pack_after_rgb(int workers) {
        // Green has been consumed by native-shot synthesis. Subseqent searches
        // use positive-mass R/B and gather their CSR original raw samples.
        for(int f=0;f<2;++f) {
            const auto& src_z=signal[f];const auto& src_m=mass[f];
            for(int rb=0;rb<2;++rb) {
                const int c=2*rb;auto& list=rb_rows[f][rb];
                list.offsets.resize(size_t(Hq)+1,0);const size_t stride=size_t(Wq)*3;
                auto spans=[&](auto work){
                    const int T=std::clamp(workers,1,std::max(1,Hq/32));
                    auto part=[&](int t){work(t*Hq/T,(t+1)*Hq/T);};
                    std::vector<hqp::Joining> pool;
                    for(int t=1;t<T;++t)pool.emplace_back(part,t);
                    part(0);
                };
                spans([&](int first,int last){for(int y=first;y<last;++y) {
                    size_t n=0;const float* m=src_m.data()+size_t(y)*stride+c;
                    for(int x=0;x<Wq;++x)n+=!(m[3*x]<=0.f);
                    list.offsets[size_t(y)+1]=n;
                }});
                for(int y=0;y<Hq;++y)list.offsets[size_t(y)+1]+=list.offsets[size_t(y)];
                list.cells.resize(list.offsets.back());
                spans([&](int first,int last){for(int y=first;y<last;++y) {
                    size_t at=list.offsets[y];const size_t p=size_t(y)*stride+c;
                    for(int x=0;x<Wq;++x)if(!(src_m[p+size_t(x)*3]<=0.f))
                        list.cells[at++]={uint32_t(x),src_m[p+size_t(x)*3],src_z[p+size_t(x)*3]};
                }});
            }
            std::vector<float>().swap(signal[f]);std::vector<float>().swap(mass[f]);
        }
        packed=true;
    }


    // Compact CSR raw R/B sample lists per 16x16 1x tile: [half in {0,1}][rb_idx in {0(R), 1(B)}]
    std::array<std::array<std::vector<uint32_t>, 2>, 2> tile_offsets;
    std::array<std::array<std::vector<RawRbSample>, 2>, 2> samples;

    // Per-pixel 1x minimum exposure coverage proxy [H1 * W1]
    std::vector<float> min_cov_1x;
};

struct RawPeakEvent {
    float x0 = 0.0f;
    float y0 = 0.0f;
    int kind_r = 0;
    float sign = 1.0f;
    float prob = 0.0f;
    float score = 0.0f;
    float max_null_s = 0.0f;
};

struct RbChannelPeakStats {
    size_t candidates = 0;
    size_t accepted = 0;
    double max_null_score = 0.0;
    double rms_injected = 0.0;
    double mean_drift = 0.0;
};

struct RawRbPeakStats {
    bool applied = false;
    RbChannelPeakStats r{};
    RbChannelPeakStats b{};
};

struct HqManifoldCombinedStats {
    ManifoldStats manifold{};
    RawRbPeakStats peaks{};
};

namespace detail {

constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr float kChi2Med = 0.4549364f;
constexpr float kNormMad = 0.67449f;
constexpr std::array<double, 3> kManifoldRadii{1.55, 3.2, 6.0};
constexpr std::array<double, 3> kPeakRadii{0.94, 1.4, 2.0};

template <typename T>
constexpr T clamp_v(T v, T lo, T hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

// cv2.BORDER_REFLECT: fedcba|abcdefgh|hgfedcb
inline int idx_reflect(int i, int n) noexcept {
    if (n <= 1) return 0;
    if (i >= 0 && i < n) return i;
    const int period = 2 * n;
    int m = i % period;
    if (m < 0) m += period;
    return (m < n) ? m : (period - 1 - m);
}

// cv2.BORDER_REFLECT_101: gfedcb|abcdefgh|gfedcba
inline int idx_reflect101(int i, int n) noexcept {
    if (n <= 1) return 0;
    if (i >= 0 && i < n) return i;
    const int period = 2 * (n - 1);
    int m = i % period;
    if (m < 0) m += period;
    return (m < n) ? m : (period - m);
}

// Synchronous, disjoint ranges, dynamic scheduling on 8P+2E. Nested users
// take their original serial loop on the executing worker to preclude stalls.
class MfRowTeam {
    std::mutex guard,jmu;std::condition_variable wake,finished;
    std::vector<hqp::Thread> workers;
    std::function<void(int,int)> task;
    std::atomic<int> cursor{0};
    int rows=0,chunk=1,nt=1,left=0;unsigned generation=0;bool stopping=false;
    static inline thread_local bool active=false;
    void consume(){
        const bool old=active;active=true;
        for(;;){int p=cursor.fetch_add(chunk,std::memory_order_relaxed);if(p>=rows)break;task(p,std::min(p+chunk,rows));}
        active=old;
    }
    void init(int n){
        if(!workers.empty())return;
        for(int i=1;i<n;++i)workers.emplace_back([&,i]{
            std::unique_lock<std::mutex> l(jmu);unsigned seen=0;
            for(;;){
                wake.wait(l,[&]{return stopping||generation!=seen;});if(stopping)return;seen=generation;
                if(i>=nt)continue;
                l.unlock();consume();l.lock();if(--left==0)finished.notify_one();
            }
        });
    }
public:
    ~MfRowTeam(){{std::lock_guard<std::mutex> l(jmu);stopping=true;}wake.notify_all();for(auto& w:workers)w.join();}
    template<class F>void run(int n,int threads,F&& fn,int floor){
        if(n<=0)return;
        const int count=std::min(threads,std::max(1,n/std::max(1,floor)));
        if(count<2||active){fn(0,n);return;}
        std::unique_lock<std::mutex> g(guard);
        init(std::max(threads,10));
        const int width=std::min<int>(count,workers.size()+1);
        {std::lock_guard<std::mutex> l(jmu);task=std::forward<F>(fn);rows=n;chunk=std::max(1,(n+width*8-1)/(width*8));
            nt=width;left=width-1;cursor.store(0,std::memory_order_relaxed);++generation;}
        wake.notify_all();consume();
        {std::unique_lock<std::mutex> l(jmu);finished.wait(l,[&]{return !left;});task={};}
    }
};
inline thread_local MfRowTeam* hq40_local=nullptr;
inline MfRowTeam& mf_team(){static MfRowTeam t;return hq40_local?*hq40_local:t;}
inline thread_local const std::atomic<int>* returned_slots=nullptr;
inline thread_local const std::atomic<int>* returned_early=nullptr;
template<class Fn> inline void parallel_rows(int n,int threads,Fn&& fn,int min_rows_per_thread=16){
    if(threads>2){
        if(returned_slots)threads+=returned_slots->load(std::memory_order_acquire);
        if(returned_early)threads+=returned_early->load(std::memory_order_acquire);
    }
    mf_team().run(n,threads,std::forward<Fn>(fn),min_rows_per_thread);
}

inline double expit(double x) noexcept {
    const double u = clamp_v(x, -80.0, 80.0);
    return 1.0 / (1.0 + std::exp(-u));
}

// Same order statistic as nth_element: the three inputs are squared and
// nonnegative. Select the top 11 bits, then copy only observations sharing
// the wanted prefix and select in that tiny bucket. Operate on all colours
// in one pass; conditional noise-ratio masks can be different by channel.
template<class Fn> inline void median3(int h,int w,int my,int mx,int nth,Fn&& sample,float fallback,float* med){
    constexpr int N=2048;
    const int H=h-2*my,W=w-2*mx,nt=std::max(1,std::min(nth,H/4));
    struct Hist{alignas(64) uint32_t a[3][N]{};};
    std::vector<Hist> hist(nt);
    parallel_rows(nt,nt,[&](int lo,int hi){for(int t=lo;t<hi;++t){
        for(int y=my+H*t/nt;y<my+H*(t+1)/nt;++y)for(int x=mx;x<mx+W;++x){
            int p=y*w+x;
            for(int c=0;c<3;++c){float v;if(sample(p,c,v))++hist[t].a[c][std::bit_cast<uint32_t>(v)>>21];}
        }
    }},1);
    int a[3]{},b[3]{};size_t l[3]{},u[3]{},total[3]{};
    for(int c=0;c<3;++c){
        uint32_t hh[N]{};for(int t=0;t<nt;++t)for(int i=0;i<N;++i)hh[i]+=hist[t].a[c][i];
        size_t n=0;for(auto k:hh)n+=k;total[c]=n;if(!n)continue;
        l[c]=(n-1)/2;u[c]=n/2;
        for(int i=0;i<N;++i){if(l[c]<hh[i]){a[c]=i;break;}l[c]-=hh[i];}
        for(int i=0;i<N;++i){if(u[c]<hh[i]){b[c]=i;break;}u[c]-=hh[i];}
    }
    using Part=std::array<std::array<std::vector<float>,2>,3>;std::vector<Part> groups(nt);
    parallel_rows(nt,nt,[&](int lo,int hi){for(int t=lo;t<hi;++t){
        for(int c=0;c<3;++c){groups[t][c][0].reserve(hist[t].a[c][a[c]]);if(b[c]!=a[c])groups[t][c][1].reserve(hist[t].a[c][b[c]]);}
        for(int y=my+H*t/nt;y<my+H*(t+1)/nt;++y)for(int x=mx;x<mx+W;++x){
            int p=y*w+x;for(int c=0;c<3;++c){float v;if(!sample(p,c,v))continue;int i=int(std::bit_cast<uint32_t>(v)>>21);
                if(i==a[c])groups[t][c][0].push_back(v);else if(i==b[c])groups[t][c][1].push_back(v);}
        }
    }},1);
    for(int c=0;c<3;++c){
        if(!total[c] || (fallback==-2.f && total[c]<=64u)){med[c]=fallback;continue;}
        float k[2];
        if(a[c]==b[c]&&l[c]==u[c]) {
            std::vector<float> v;
            for(auto& g:groups)v.insert(v.end(),g[c][0].begin(),g[c][0].end());
            std::nth_element(v.begin(),v.begin()+ptrdiff_t(l[c]),v.end());med[c]=v[l[c]];
        }else{
            std::vector<float> v;
            for(int j=0;j<2;++j){
                if(j==0||a[c]!=b[c]){v.clear();for(auto& z:groups)v.insert(v.end(),z[c][j].begin(),z[c][j].end());}
                size_t idx=j?u[c]:l[c];std::nth_element(v.begin(),v.begin()+ptrdiff_t(idx),v.end());k[j]=v[idx];
            }
            med[c]=.5f*(k[0]+k[1]);
        }
    }
}

// Propose two median brackets with a stratified subset, then certify BOTH
// central ranks with one complete scan (including every excluded/eligible
// observation and both tie populations). An unsuccessful bracket uses Photon.
inline bool pk_rank3(int h,int w,int my,int mx,int nt,const float* value,const float* noise,const float* signal,float out[3]){
#if defined(__aarch64__) && defined(HQ_FROZEN_M1_ARITHMETIC)
    const int H=h-2*my,W=w-2*mx;const int64_t N=int64_t(H)*W;if(N<65536||N>INT32_MAX)return false;
    constexpr int ns=8192;std::vector<uint32_t> pick[3];for(auto& p:pick)p.reserve(ns);
    uint32_t lo[3],hi[3];
    for(int i=0;i<ns;++i){const auto first=int64_t(i)*N/ns,last=int64_t(i+1)*N/ns;
        uint32_t hsh=(unsigned(i)^0x43d3f18bu)*0x9e3779b9u;hsh=(hsh^(hsh>>17))*0x21f0aaadu;hsh^=hsh>>15;
        const int j=int(first+int(hsh%uint32_t(last-first))),y=j/W,x=j-y*W;const size_t p=(size_t(y+my)*w+x+mx)*3;
        for(int c=0;c<3;++c){float v=value[p+c];if(noise){auto z=noise[p+c];if(!(signal[p+c]/z<.4f))continue;v=(v*v)/z;}
            const auto key=std::bit_cast<uint32_t>(v);if(key>=0x7f800000u)return false;pick[c].push_back(key);}
    }
    for(int c=0;c<3;++c){auto& q=pick[c];if(q.size()<2){lo[c]=hi[c]=0;continue;}std::sort(q.begin(),q.end());
        size_t d=std::clamp<size_t>(size_t(2.5*std::sqrt(double(q.size()))),1,q.size()/2);
        lo[c]=q[q.size()/2-d];hi[c]=q[std::min(q.size()-1,q.size()/2+d)];}
    struct alignas(64) Part{uint32_t counts[3][5]{};std::vector<uint32_t> center[3];bool bad=false;};
    const int T=std::max(1,std::min(nt,H/4));std::vector<Part> parts(T);
    parallel_rows(T,T,[&](int l,int u){for(int tid=l;tid<u;++tid){
        auto& a=parts[tid];const int y0=my+tid*H/T,y1=my+(tid+1)*H/T;
        const size_t cap=size_t(y1-y0)*W/8+256;for(auto& v:a.center)v.reserve(std::min(cap,size_t(y1-y0)*W/20+128));
        uint32x4_t count[3][5]{},err{};
        for(int y=y0;y<y1;++y){const size_t off=(size_t(y)*w+mx)*3;int x=0;
            for(;x+4<=W;x+=4){auto v=vld3q_f32(value+off+3*x);uint32x4_t take[3];for(auto& a0:take)a0=vdupq_n_u32(~0u);
                if(noise){auto n=vld3q_f32(noise+off+3*x),s=vld3q_f32(signal+off+3*x);
                    for(int c=0;c<3;++c){take[c]=(s.val[c]/n.val[c])<.40f;v.val[c]=(v.val[c]*v.val[c])/n.val[c];}}
                for(int c=0;c<3;++c){auto key=vreinterpretq_u32_f32(v.val[c]);auto use=take[c];const auto low=vdupq_n_u32(lo[c]),high=vdupq_n_u32(hi[c]);
                    err|=use&(key>=0x7f800000u);auto inside=use&(key>low)&(key<high);
                    count[c][0]-=use;count[c][1]-=use&(key<low);count[c][2]-=use&(key==low);count[c][3]-=inside;count[c][4]-=use&(key==high);
                    if(vmaxvq_u32(inside)&&a.center[c].size()+4<=cap)for(int j=0;j<4;++j)if(inside[j])a.center[c].push_back(key[j]);}
            }
            for(;x<W;++x)for(int c=0;c<3;++c){size_t i=off+3*x+c;float v=value[i];
                if(noise){float n=noise[i];if(!(signal[i]/n<.4f))continue;v=(v*v)/n;}
                uint32_t m=std::bit_cast<uint32_t>(v);if(m>=0x7f800000u)a.bad=true;
                auto* C=a.counts[c];++C[0];C[1]+=m<lo[c];C[2]+=m==lo[c];C[4]+=m==hi[c];if(m>lo[c]&&m<hi[c]){++C[3];if(a.center[c].size()<cap)a.center[c].push_back(m);}}
        }
        a.bad|=vmaxvq_u32(err)!=0;for(int c=0;c<3;++c)for(int j=0;j<5;++j)a.counts[c][j]+=vaddvq_u32(count[c][j]);
    }},1);
    for(const auto& t:parts)if(t.bad)return false;
    for(int c=0;c<3;++c){uint32_t a[5]{};size_t saved=0;for(const auto& t:parts){for(int j=0;j<5;++j)a[j]+=t.counts[c][j];saved+=t.center[c].size();}
        const unsigned n=a[0];if(!n||(noise&&n<=64)){out[c]=noise?-2.f:-1.f;continue;}
        const unsigned l=(n-1)/2,u=n/2,le=a[1]+a[2],me=le+a[3],he=me+(lo[c]==hi[c]?0:a[4]);
        if(l<a[1]||u>=he)return false;
        std::vector<uint32_t> buf;if(l<me&&u>=le&&a[3]){if(saved!=a[3])return false;buf.reserve(saved);
            for(auto& t:parts)buf.insert(buf.end(),t.center[c].begin(),t.center[c].end());}
        auto at=[&](unsigned j){if(j<le)return lo[c];if(j>=me)return hi[c];auto k=buf.begin()+(j-le);
            std::nth_element(buf.begin(),k,buf.end());return *k;};auto high=at(u),low=high;
        if(l!=u){if(l>=le&&u<me)low=*std::max_element(buf.begin(),buf.begin()+(u-le));else low=at(l);}
        float lv=std::bit_cast<float>(low),hv=std::bit_cast<float>(high);
        out[c]=n&1?hv:.5f*(lv+hv);
    }
    return true;
#else
    (void)h;(void)w;(void)my;(void)mx;(void)nt;(void)value;(void)noise;(void)signal;(void)out;return false;
#endif
}

inline float median_inplace(std::vector<float>& v) {
    if (v.empty()) return 0.0f;
    const size_t n = v.size();
    const size_t mid = n / 2u;
    std::nth_element(v.begin(), v.begin() + ptrdiff_t(mid), v.end());
    const float hi = v[mid];
    if ((n & 1u) != 0u) return hi;
    const float lo = *std::max_element(v.begin(), v.begin() + ptrdiff_t(mid));
    return 0.5f * (lo + hi);
}

// Exact OpenCV CV_32F Gaussian kernel (ksize = round(sigma * 8 + 1) | 1)
inline void make_cv_gaussian_kernel(double sigma, std::vector<float>& ker) {
    if (!(sigma > 0.0)) {
        ker.assign(1u, 1.0f);
        return;
    }
    const int ksize = std::max(1, int(std::nearbyint(sigma * 8.0 + 1.0)) | 1);
    const int rad = (ksize - 1) / 2;
    ker.resize(static_cast<size_t>(ksize));
    double sum = 0.0;
    std::vector<double> kd(static_cast<size_t>(ksize));
    for (int i = -rad; i <= rad; ++i) {
        const double u = double(i) / sigma;
        const double w = std::exp(-0.5 * u * u);
        kd[static_cast<size_t>(i + rad)] = w;
        sum += w;
    }
    const double inv = (sum > 0.0) ? (1.0 / sum) : 1.0;
    for (int i = 0; i < ksize; ++i) {
        ker[static_cast<size_t>(i)] = float(kd[static_cast<size_t>(i)] * inv);
    }
}

// Quadratic-reproducing 1D Gaussian + zero-sum skirt kernels from precision_field.py:kernels(r)
inline void make_poly_kernels(double r, std::vector<float>& g, std::vector<float>& q) {
    const int rad = std::max(1, int(std::ceil(4.0 * r)));
    const int klen = 2 * rad + 1;
    std::vector<double> gd(static_cast<size_t>(klen)), qd(static_cast<size_t>(klen));
    double gsum = 0.0;
    for (int i = -rad; i <= rad; ++i) {
        const double u = double(i) / r;
        const double w = std::exp(-0.5 * u * u);
        gd[size_t(i + rad)] = w;
        gsum += w;
    }
    const double inv_gsum = 1.0 / gsum;
    double moment = 0.0;
    for (int i = -rad; i <= rad; ++i) {
        gd[size_t(i + rad)] *= inv_gsum;
        const double x2 = double(i) * double(i);
        moment += gd[size_t(i + rad)] * x2;
    }
    double qx2 = 0.0;
    for (int i = -rad; i <= rad; ++i) {
        const double x2 = double(i) * double(i);
        const double v = (x2 - moment) * gd[size_t(i + rad)];
        qd[size_t(i + rad)] = v;
        qx2 += v * x2;
    }
    const double scale_q = (std::fabs(qx2) > 1e-30) ? (moment / qx2) : 0.0;
    g.resize(size_t(klen));
    q.resize(size_t(klen));
    for (int i = 0; i < klen; ++i) {
        g[size_t(i)] = float(gd[size_t(i)]);
        q[size_t(i)] = float(qd[size_t(i)] * scale_q);
    }
}

template <int C>
inline void sep_symmetric_reflect(
    const float* src, float* dst, int H, int W,
    const float* kx, int rad_x, const float* ky, int rad_y,
    std::vector<float>& tmp, int n_threads
) {
    const size_t total = size_t(H) * size_t(W) * size_t(C);
    if (H <= 0 || W <= 0) return;
    tmp.resize(total);

    parallel_rows(H, n_threads, [&](int y0, int y1) {
        const int x_in0 = std::min(W, rad_x);
        const int x_in1 = std::max(x_in0, W - rad_x);
        const float wx0 = kx[rad_x];
        for (int y = y0; y < y1; ++y) {
            const float* __restrict srow = src + size_t(y) * size_t(W) * size_t(C);
            float* __restrict drow = tmp.data() + size_t(y) * size_t(W) * size_t(C);
            for (int x = 0; x < x_in0; ++x) {
                double acc[C]{};
                for (int k = -rad_x; k <= rad_x; ++k) {
                    const double w = double(kx[k + rad_x]);
                    const float* p = srow + size_t(idx_reflect(x + k, W)) * size_t(C);
                    for (int c = 0; c < C; ++c) acc[c] += w * double(p[c]);
                }
                for (int c = 0; c < C; ++c) drow[x * C + c] = float(acc[c]);
            }
            for (int x = x_in0; x < x_in1; ++x) {
                float acc[C];
                for (int c = 0; c < C; ++c) acc[c] = wx0 * srow[x * C + c];
                for (int k = 1; k <= rad_x; ++k) {
                    const float w = kx[rad_x + k];
                    const float* pm = srow + size_t(x - k) * size_t(C);
                    const float* pp = srow + size_t(x + k) * size_t(C);
                    for (int c = 0; c < C; ++c) acc[c] += w * (pm[c] + pp[c]);
                }
                for (int c = 0; c < C; ++c) drow[x * C + c] = acc[c];
            }
            for (int x = x_in1; x < W; ++x) {
                double acc[C]{};
                for (int k = -rad_x; k <= rad_x; ++k) {
                    const double w = double(kx[k + rad_x]);
                    const float* p = srow + size_t(idx_reflect(x + k, W)) * size_t(C);
                    for (int c = 0; c < C; ++c) acc[c] += w * double(p[c]);
                }
                for (int c = 0; c < C; ++c) drow[x * C + c] = float(acc[c]);
            }
        }
    });

    const size_t stride = size_t(W) * size_t(C);
    const float* __restrict tptr = tmp.data();
    parallel_rows(H, n_threads, [&](int y0, int y1) {
        const float wy0 = ky[rad_y];
        for (int y = y0; y < y1; ++y) {
            float* __restrict drow = dst + size_t(y) * stride;
            const float* __restrict crow = tptr + size_t(y) * stride;
            for (size_t i = 0; i < stride; ++i) drow[i] = wy0 * crow[i];
            for (int k = 1; k <= rad_y; ++k) {
                const float w = ky[rad_y + k];
                const float* __restrict rm = tptr + size_t(idx_reflect(y - k, H)) * stride;
                const float* __restrict rp = tptr + size_t(idx_reflect(y + k, H)) * stride;
                for (size_t i = 0; i < stride; ++i) {
                    drow[i] += w * (rm[i] + rp[i]);
                }
            }
        }
    });
}

template <int C>
inline void gauss_reflect(
    const float* src, float* dst, int H, int W, double sigma,
    std::vector<float>& tmp, std::vector<float>& ker, int n_threads
) {
    make_cv_gaussian_kernel(sigma, ker);
    const int rad = int(ker.size() / 2u);
    if(niji_mf_gauss(src,dst,H,W,C,rad,ker.data()))return;
    sep_symmetric_reflect<C>(src, dst, H, W, ker.data(), rad, ker.data(), rad, tmp, n_threads);
}

// Fused 2-pass exact evaluation of poly(z, r) = sep(z, g, g) - sep(z, q, g) - sep(z, g, q)
template <int C>
inline void poly_reflect(
    const float* src, float* dst, int H, int W, double r,
    std::vector<float>& tmp_g, std::vector<float>& tmp_gmq, int n_threads
) {
    if (H <= 0 || W <= 0) return;
    std::vector<float> g, q;
    make_poly_kernels(r, g, q);
    const int rad = int(g.size() / 2u);
    std::vector<float> gmq(g.size());
    for (size_t i = 0; i < g.size(); ++i) gmq[i] = g[i] - q[i];
    if(niji_mf_poly(src,dst,H,W,C,rad,g.data(),q.data(),gmq.data()))return;

    const size_t total = size_t(H) * size_t(W) * size_t(C);
    tmp_g.resize(total);
    tmp_gmq.resize(total);

    parallel_rows(H, n_threads, [&](int y0, int y1) {
        const int x_in0 = std::min(W, rad);
        const int x_in1 = std::max(x_in0, W - rad);
        const float wg0 = g[size_t(rad)];
        const float wd0 = gmq[size_t(rad)];
        for (int y = y0; y < y1; ++y) {
            const float* __restrict srow = src + size_t(y) * size_t(W) * size_t(C);
            float* __restrict rg = tmp_g.data() + size_t(y) * size_t(W) * size_t(C);
            float* __restrict rd = tmp_gmq.data() + size_t(y) * size_t(W) * size_t(C);
            for (int x = 0; x < x_in0; ++x) {
                double ag[C]{}, ad[C]{};
                for (int k = -rad; k <= rad; ++k) {
                    const double wg = double(g[size_t(k + rad)]);
                    const double wd = double(gmq[size_t(k + rad)]);
                    const float* p = srow + size_t(idx_reflect(x + k, W)) * size_t(C);
                    for (int c = 0; c < C; ++c) {
                        ag[c] += wg * double(p[c]);
                        ad[c] += wd * double(p[c]);
                    }
                }
                for (int c = 0; c < C; ++c) {
                    rg[x * C + c] = float(ag[c]);
                    rd[x * C + c] = float(ad[c]);
                }
            }
            for (int x = x_in0; x < x_in1; ++x) {
                double ag[C], ad[C];
                for (int c = 0; c < C; ++c) {
                    ag[c] = double(wg0) * double(srow[x * C + c]);
                    ad[c] = double(wd0) * double(srow[x * C + c]);
                }
                for (int k = 1; k <= rad; ++k) {
                    const double wg = double(g[size_t(rad + k)]);
                    const double wd = double(gmq[size_t(rad + k)]);
                    const float* pm = srow + size_t(x - k) * size_t(C);
                    const float* pp = srow + size_t(x + k) * size_t(C);
                    for (int c = 0; c < C; ++c) {
                        const double s = double(pm[c]) + double(pp[c]);
                        ag[c] += wg * s;
                        ad[c] += wd * s;
                    }
                }
                for (int c = 0; c < C; ++c) {
                    rg[x * C + c] = float(ag[c]);
                    rd[x * C + c] = float(ad[c]);
                }
            }
            for (int x = x_in1; x < W; ++x) {
                double ag[C]{}, ad[C]{};
                for (int k = -rad; k <= rad; ++k) {
                    const double wg = double(g[size_t(k + rad)]);
                    const double wd = double(gmq[size_t(k + rad)]);
                    const float* p = srow + size_t(idx_reflect(x + k, W)) * size_t(C);
                    for (int c = 0; c < C; ++c) {
                        ag[c] += wg * double(p[c]);
                        ad[c] += wd * double(p[c]);
                    }
                }
                for (int c = 0; c < C; ++c) {
                    rg[x * C + c] = float(ag[c]);
                    rd[x * C + c] = float(ad[c]);
                }
            }
        }
    });

    const size_t stride = size_t(W) * size_t(C);
    const float* __restrict pg = tmp_g.data();
    const float* __restrict pd = tmp_gmq.data();
    parallel_rows(H, n_threads, [&](int y0, int y1) {
        const double wg0 = double(g[size_t(rad)]);
        const double wq0 = double(q[size_t(rad)]);
        std::vector<double> acc(stride);
        for (int y = y0; y < y1; ++y) {
            const float* __restrict cg = pg + size_t(y) * stride;
            const float* __restrict cd = pd + size_t(y) * stride;
            for (size_t i = 0; i < stride; ++i) {
                acc[i] = wg0 * double(cd[i]) - wq0 * double(cg[i]);
            }
            for (int k = 1; k <= rad; ++k) {
                const double wg = double(g[size_t(rad + k)]);
                const double wq = double(q[size_t(rad + k)]);
                const size_t ym = size_t(idx_reflect(y - k, H)) * stride;
                const size_t yp = size_t(idx_reflect(y + k, H)) * stride;
                const float* __restrict d_m = pd + ym;
                const float* __restrict d_p = pd + yp;
                const float* __restrict g_m = pg + ym;
                const float* __restrict g_p = pg + yp;
                for (size_t i = 0; i < stride; ++i) {
                    acc[i] += wg * (double(d_m[i]) + double(d_p[i]))
                            - wq * (double(g_m[i]) + double(g_p[i]));
                }
            }
            float* __restrict drow = dst + size_t(y) * stride;
            for (size_t i = 0; i < stride; ++i) drow[i] = float(acc[i]);
        }
    });
}

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(HQ_FROZEN_M1_ARITHMETIC)
// Full-width Q4: evaluate the exact reference H->rounded FLOAT->V operator
// in contiguous x tesserae. Neighbor support and reflection use GLOBAL indices.
inline void exact_ring_blur(const float* src,float* dst,int H,int W,int rad,
                            const std::vector<float>& ker,int nth) {
    const int Ws=(W+1)/2,Hs=(H+1)/2,xb=112,nt=(Ws+xb-1)/xb;
    const int rounded=rad&~3,left=std::min(Ws,(rad+1)/2),right=std::max(left,(W-1-rad)/2+1);
    const float w0=ker[rad];
    auto sep=[](float a,float p,float w) {
#pragma clang fp contract(off)
        return a+p*w;
    };
    auto sepv=[](float32x4_t a,float32x4_t p,float w) {
#pragma clang fp contract(off)
        return vaddq_f32(a,vmulq_n_f32(p,w));
    };
    parallel_rows(nt,nth,[&](int lo,int hi){
        for(int t=lo;t<hi;++t) {
            const int first=t*xb,last=std::min(Ws,first+xb),span=2*(last-first);
            const int s0=(std::max(0,first*2-rad)/2)*2,s1=std::min(W,2*(last-1)+rad+1);
            const int nr=std::min(H,2*rad+1);
            std::vector<float> buf(size_t(nr)*span),even((s1-s0+2)/2*2),odd(even.size());
            std::vector<int> keys(nr,-1);
            std::vector<const float*> minus(rad+1),plus(rad+1);
#ifdef HQ_EXACT_EMPTY_ROWS
            std::vector<unsigned char> positive_zero(nr,0);
            std::vector<int> taps(rad+1);
#endif
            auto row=[&](int y)->const float* {
                const int r=y%nr;float* d=buf.data()+size_t(r)*span;
                if(keys[r]==y)return d;
                keys[r]=y;const float* sr=src+size_t(y)*W*2;
#ifdef HQ_EXACT_EMPTY_ROWS
                // An empty registered CFA row/support contains positive zero
                // in both residual and mass. Signed -0 is kept on the full path.
                uint32_t any=0;
                for(int j=s0*2;j<s1*2;++j){uint32_t bits;std::memcpy(&bits,sr+j,sizeof(bits));any|=bits;}
                positive_zero[r]=!any;
                if(!any){std::fill_n(d,span,0.f);return d;}
#endif
                for(int x=s0;x<s1;++x)
                    std::memcpy((x&1?odd.data():even.data())+((x-s0)/2)*2,sr+x*2,2*sizeof(float));
                auto scalar=[&](int x){
                    float a[2]{};const int u=x*2;
                    if(x>=left && x<right){
                        a[0]=w0*sr[2*u];a[1]=w0*sr[2*u+1];
                        for(int k=1;k<=rad;++k)for(int c=0;c<2;++c){
                            const float h=sr[2*(u-k)+c]+sr[2*(u+k)+c];
                            a[c]=k<=rounded?sep(a[c],h,ker[rad+k]):std::fma(h,ker[rad+k],a[c]);
                        }
                    }else{
                        for(int k=-rad;k<=rad;++k){
                            const float* p=sr+2*idx_reflect(u+k,W);
                            for(int c=0;c<2;++c)a[c]=std::fma(ker[rad+k],p[c],a[c]);
                        }
                    }
                    std::memcpy(d+2*(x-first),a,2*sizeof(float));
                };
                int x=first;
                for(;x<std::min(last,left);++x)scalar(x);
                for(;x+8<=std::min(last,right);x+=8){
                    const int a=x*2-s0;float32x4_t acc[4];
                    for(int i=0;i<4;++i)acc[i]=vmulq_n_f32(vld1q_f32(even.data()+a+4*i),w0);
                    for(int k=1;k<=rounded;++k){
                        const float* sp=k&1?odd.data():even.data();
                        const float* l=sp+a-2*((k+1)/2),*r0=sp+a+2*(k/2);
                        for(int i=0;i<4;++i)acc[i]=sepv(acc[i],vaddq_f32(vld1q_f32(l+4*i),vld1q_f32(r0+4*i)),ker[rad+k]);
                    }
                    for(int k=rounded+1;k<=rad;++k){
                        const float* sp=k&1?odd.data():even.data();
                        const float* l=sp+a-2*((k+1)/2),*r0=sp+a+2*(k/2);
                        for(int i=0;i<4;++i)acc[i]=vfmaq_n_f32(acc[i],vaddq_f32(vld1q_f32(l+4*i),vld1q_f32(r0+4*i)),ker[rad+k]);
                    }
                    for(int i=0;i<4;++i)vst1q_f32(d+2*(x-first)+4*i,acc[i]);
                }
                for(;x<last;++x)scalar(x);
                return d;
            };
            for(int ys=0;ys<Hs;++ys){
                const int y=2*ys;const float* cen=row(y);
                int nk=rad;
#ifdef HQ_EXACT_EMPTY_ROWS
                bool last_zero=false;nk=0;
#endif
                for(int k=1;k<=rad;++k){
                    const int ym=idx_reflect(y-k,H),yp=idx_reflect(y+k,H);
                    minus[k]=row(ym);plus[k]=row(yp);
#ifdef HQ_EXACT_EMPTY_ROWS
                    const bool zero=positive_zero[ym%nr]&&positive_zero[yp%nr];
                    // Keep the FIRST +0 of every run: (-0)+(+0) is +0.
                    // Subsequent identical +0 additions are idempotent.
                    if(!zero || !last_zero)taps[++nk]=k;
                    last_zero=zero;
#endif
                }
                float* out=dst+(size_t(ys)*Ws+first)*2;
                int i=0;for(;i+16<=span;i+=16){
                    float32x4_t a[4];for(int g=0;g<4;++g)a[g]=vmulq_n_f32(vld1q_f32(cen+i+4*g),w0);
                    for(int j=1;j<=nk;++j)for(int g=0;g<4;++g){
#ifdef HQ_EXACT_EMPTY_ROWS
                        const int k=taps[j];
#else
                        const int k=j;
#endif
                        const auto m=vld1q_f32(minus[k]+i+4*g),p=vld1q_f32(plus[k]+i+4*g);
                        a[g]=vfmaq_n_f32(a[g],vaddq_f32(m,p),ker[rad+k]);
                    }
                    for(int g=0;g<4;++g)vst1q_f32(out+i+4*g,a[g]);
                }
                for(;i<span;++i){
                    float a=w0*cen[i];for(int j=1;j<=nk;++j){
#ifdef HQ_EXACT_EMPTY_ROWS
                        const int k=taps[j];
#else
                        const int k=j;
#endif
                        a=std::fma(ker[rad+k],minus[k][i]+plus[k][i],a);
                    }out[i]=a;
                }
            }
        }
    },1);
}
#endif

// Strided Gaussian blur: exact equivalent of cv2.GaussianBlur(src, (0,0), sigma, BORDER_REFLECT)[::step, ::step]
template <int C>
inline void gauss_reflect_strided(
    const float* src, float* dst, int H, int W, int step, double sigma,
    std::vector<float>& tmp_h, std::vector<float>& ker, int n_threads
) {
    const int Hs = (H + step - 1) / step;
    const int Ws = (W + step - 1) / step;
    if (Hs <= 0 || Ws <= 0) return;

    make_cv_gaussian_kernel(sigma, ker);
    const int rad = int(ker.size() / 2u);
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(HQ_FROZEN_M1_ARITHMETIC)
    if constexpr(C==2) if(step==2 && Ws>=256) {
        exact_ring_blur(src,dst,H,W,rad,ker,n_threads);return;
    }
#endif
    tmp_h.resize(size_t(H) * size_t(Ws) * size_t(C));

    parallel_rows(H, n_threads, [&](int y0, int y1) {
        const float w0 = ker[size_t(rad)];
        for (int y = y0; y < y1; ++y) {
            const float* __restrict srow = src + size_t(y) * size_t(W) * size_t(C);
            float* __restrict drow = tmp_h.data() + size_t(y) * size_t(Ws) * size_t(C);
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(HQ_FROZEN_M1_ARITHMETIC)
            // Work on two phases of the Q4 plane. 16 consecutive FLOAT
            // channels hold eight output sites (R/B residual plus mass). The
            // M1 release vectorizer used rounded products for full groups of
            // four taps and fmadd for the last 0..3. Preserve BOTH roundings.
            if constexpr(C==2) if(step==2) {
                const int left=std::min(Ws,(rad+1)/2);
                const int right=std::max(left,(W-1-rad)/2+1);
                const int rounded=rad&~3;
                auto separated=[](float a,float s,float w) {
#pragma clang fp contract(off)
                    return a + s*w;
                };
                auto sepv=[](float32x4_t a,float32x4_t s,float w) {
#pragma clang fp contract(off)
                    return vaddq_f32(a,vmulq_n_f32(s,w));
                };
                std::vector<float> even(size_t(Ws)*2),odd(size_t(W/2)*2);
                for(int x=0;x<W;++x) {
                    float* u=(x&1?odd.data():even.data())+(x/2)*2;
                    std::memcpy(u,srow+2*x,2*sizeof(float));
                }
                auto scalar=[&](int xs){
                    const int x=xs*2;
                    float a[2]{};
                    if(x>=rad && x+rad<W){
                        a[0]=w0*srow[2*x];a[1]=w0*srow[2*x+1];
                        for(int k=1;k<=rad;++k){const float* l=srow+2*(x-k),*r=srow+2*(x+k);
                            const float w=ker[size_t(rad+k)];
                            if(k<=rounded){a[0]=separated(a[0],l[0]+r[0],w);a[1]=separated(a[1],l[1]+r[1],w);}
                            else {a[0]=std::fma(l[0]+r[0],w,a[0]);a[1]=std::fma(l[1]+r[1],w,a[1]);}}
                    }else{
                        for(int k=-rad;k<=rad;++k){const float* p=srow+2*idx_reflect(x+k,W);
                            const float w=ker[size_t(rad+k)];a[0]=std::fma(w,p[0],a[0]);a[1]=std::fma(w,p[1],a[1]);}
                    }
                    drow[2*xs]=a[0];drow[2*xs+1]=a[1];
                };
                for(int xs=0;xs<left;++xs)scalar(xs);
                int xs=left;
                for(;xs+8<=right;xs+=8){
                    const int a=xs*2;
                    float32x4_t acc0=vmulq_n_f32(vld1q_f32(even.data()+a),w0);
                    float32x4_t acc1=vmulq_n_f32(vld1q_f32(even.data()+a+4),w0);
                    float32x4_t acc2=vmulq_n_f32(vld1q_f32(even.data()+a+8),w0);
                    float32x4_t acc3=vmulq_n_f32(vld1q_f32(even.data()+a+12),w0);
                    int k=1;
                    for(;k<=rounded;++k){
                        const float* plane=k&1?odd.data():even.data();
                        const float* l=plane+a-2*((k+1)/2),*r=plane+a+2*(k/2);
                        const float w=ker[size_t(rad+k)];
                        acc0=sepv(acc0,vaddq_f32(vld1q_f32(l),vld1q_f32(r)),w);
                        acc1=sepv(acc1,vaddq_f32(vld1q_f32(l+4),vld1q_f32(r+4)),w);
                        acc2=sepv(acc2,vaddq_f32(vld1q_f32(l+8),vld1q_f32(r+8)),w);
                        acc3=sepv(acc3,vaddq_f32(vld1q_f32(l+12),vld1q_f32(r+12)),w);
                    }
                    for(;k<=rad;++k){
                        const float* plane=k&1?odd.data():even.data();
                        const float* l=plane+a-2*((k+1)/2),*r=plane+a+2*(k/2);
                        const float w=ker[size_t(rad+k)];
                        acc0=vfmaq_n_f32(acc0,vaddq_f32(vld1q_f32(l),vld1q_f32(r)),w);
                        acc1=vfmaq_n_f32(acc1,vaddq_f32(vld1q_f32(l+4),vld1q_f32(r+4)),w);
                        acc2=vfmaq_n_f32(acc2,vaddq_f32(vld1q_f32(l+8),vld1q_f32(r+8)),w);
                        acc3=vfmaq_n_f32(acc3,vaddq_f32(vld1q_f32(l+12),vld1q_f32(r+12)),w);
                    }
                    vst1q_f32(drow+a,acc0);vst1q_f32(drow+a+4,acc1);
                    vst1q_f32(drow+a+8,acc2);vst1q_f32(drow+a+12,acc3);
                }
                for(;xs<Ws;++xs)scalar(xs);
                continue;
            }
#endif

            for (int xs = 0; xs < Ws; ++xs) {
                const int x = xs * step;
                if (x >= rad && x + rad < W) {
                    float acc[C];
                    for (int c = 0; c < C; ++c) acc[c] = w0 * srow[x * C + c];
                    for (int k = 1; k <= rad; ++k) {
                        const float w = ker[size_t(rad + k)];
                        const float* pm = srow + size_t(x - k) * size_t(C);
                        const float* pp = srow + size_t(x + k) * size_t(C);
                        for (int c = 0; c < C; ++c) acc[c] += w * (pm[c] + pp[c]);
                    }
                    for (int c = 0; c < C; ++c) drow[xs * C + c] = acc[c];
                } else {
                    float acc[C]{};
                    for (int k = -rad; k <= rad; ++k) {
                        const float w = ker[size_t(k + rad)];
                        const float* p = srow + size_t(idx_reflect(x + k, W)) * size_t(C);
                        for (int c = 0; c < C; ++c) acc[c] += w * p[c];
                    }
                    for (int c = 0; c < C; ++c) drow[xs * C + c] = acc[c];
                }
            }
        }
    });

    const size_t stride_s = size_t(Ws) * size_t(C);
    const float* __restrict tptr = tmp_h.data();
    parallel_rows(Hs, n_threads, [&](int ys0, int ys1) {
        const float w0 = ker[size_t(rad)];
        for (int ys = ys0; ys < ys1; ++ys) {
            const int y = ys * step;
            float* __restrict drow = dst + size_t(ys) * stride_s;
            const float* __restrict crow = tptr + size_t(y) * stride_s;
            for (size_t i = 0; i < stride_s; ++i) drow[i] = w0 * crow[i];
            for (int k = 1; k <= rad; ++k) {
                const float w = ker[size_t(rad + k)];
                const float* __restrict rm = tptr + size_t(idx_reflect(y - k, H)) * stride_s;
                const float* __restrict rp = tptr + size_t(idx_reflect(y + k, H)) * stride_s;
                for (size_t i = 0; i < stride_s; ++i) drow[i] += w * (rm[i] + rp[i]);
            }
        }
    });
}

// Cyclic Jacobi 3x3 symmetric eigensolver: eigenvalues ascending vals[0] <= vals[1] <= vals[2], top = vecs[:, 2]
inline void sym_eigen3x3(const double A_in[3][3], double vals[3], double top_vec[3]) noexcept {
    double a[3][3];
    double v[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            a[i][j] = A_in[i][j];

    for (int sweep = 0; sweep < 10; ++sweep) {
        const double off = std::fabs(a[0][1]) + std::fabs(a[0][2]) + std::fabs(a[1][2]);
        if (off <= 1e-15 * (std::fabs(a[0][0]) + std::fabs(a[1][1]) + std::fabs(a[2][2])) + 1e-30) break;
        static constexpr int kPairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        for (const auto& pr : kPairs) {
            const int p = pr[0], q = pr[1];
            const double apq = a[p][q];
            if (std::fabs(apq) <= 1e-30) continue;
            const double tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            const double t = (tau >= 0.0)
                ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
            const double c = 1.0 / std::sqrt(1.0 + t * t);
            const double s = t * c;
            a[p][p] -= t * apq;
            a[q][q] += t * apq;
            a[p][q] = a[q][p] = 0.0;
            const int r = 3 - p - q;
            const double arp = a[r][p], arq = a[r][q];
            a[r][p] = a[p][r] = c * arp - s * arq;
            a[r][q] = a[q][r] = s * arp + c * arq;
            for (int k = 0; k < 3; ++k) {
                const double vkp = v[k][p], vkq = v[k][q];
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }

    int ord[3] = {0, 1, 2};
    if (a[ord[0]][ord[0]] > a[ord[1]][ord[1]]) std::swap(ord[0], ord[1]);
    if (a[ord[1]][ord[1]] > a[ord[2]][ord[2]]) std::swap(ord[1], ord[2]);
    if (a[ord[0]][ord[0]] > a[ord[1]][ord[1]]) std::swap(ord[0], ord[1]);

    vals[0] = a[ord[0]][ord[0]];
    vals[1] = a[ord[1]][ord[1]];
    vals[2] = a[ord[2]][ord[2]];
    const int i2 = ord[2];
    const double nrm = std::sqrt(std::max(1e-30, v[0][i2] * v[0][i2] + v[1][i2] * v[1][i2] + v[2][i2] * v[2][i2]));
    top_vec[0] = v[0][i2] / nrm;
    top_vec[1] = v[1][i2] / nrm;
    top_vec[2] = v[2][i2] / nrm;
}

template <int C>
inline void bilerp_replicate_pixel(
    const float* src, int Hs, int Ws, float sy, float sx, float out[C]
) noexcept {
    sx = clamp_v(sx, 0.0f, float(std::max(0, Ws - 1)));
    sy = clamp_v(sy, 0.0f, float(std::max(0, Hs - 1)));
    const int x0 = int(sx), y0 = int(sy);
    const int x1 = std::min(x0 + 1, std::max(0, Ws - 1));
    const int y1 = std::min(y0 + 1, std::max(0, Hs - 1));
    const float fx = sx - float(x0), fy = sy - float(y0);
    const float* p00 = src + (size_t(y0) * size_t(Ws) + size_t(x0)) * size_t(C);
    const float* p01 = src + (size_t(y0) * size_t(Ws) + size_t(x1)) * size_t(C);
    const float* p10 = src + (size_t(y1) * size_t(Ws) + size_t(x0)) * size_t(C);
    const float* p11 = src + (size_t(y1) * size_t(Ws) + size_t(x1)) * size_t(C);
    const float w00 = (1.0f - fy) * (1.0f - fx);
    const float w01 = (1.0f - fy) * fx;
    const float w10 = fy * (1.0f - fx);
    const float w11 = fy * fx;
    for (int c = 0; c < C; ++c) {
        out[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
    }
}

// Cross-exposure 3x3 colour tangent tensor on [::3, ::3] subgrid (precision_field.py:_tensor)
extern "C" bool pk_cross_chart(const float*,const float*,float*,int,int,int,const float*);
inline void compute_cross_colour_tensor(
    const float* a_hwc3, const float* b_hwc3, int H1, int W1, double r,
    std::vector<float>& proj6_sub, std::vector<float>& purity_sub,
    std::vector<float>& scratch1, std::vector<float>& scratch2, int n_threads
) {
    const double sm = std::max(1.7, 0.75 * r);
    const size_t n3 = size_t(H1) * size_t(W1) * 3u;
    std::vector<float> sa(n3), sb(n3), ker;
    gauss_reflect<3>(a_hwc3, sa.data(), H1, W1, sm, scratch1, ker, n_threads);
    gauss_reflect<3>(b_hwc3, sb.data(), H1, W1, sm, scratch1, ker, n_threads);

    const int Hs = (H1 + 2) / 3;
    const int Ws = (W1 + 2) / 3;
    const size_t ns = size_t(Hs) * size_t(Ws);
    scratch2.resize(ns * 6u);
    const double tsize = std::max(4.5, 2.2 * r);
    make_cv_gaussian_kernel(tsize,ker);
    if(!pk_cross_chart(sa.data(),sb.data(),scratch2.data(),H1,W1,int(ker.size()/2),ker.data())){
    // 6 symmetric upper-triangle components: (0,0), (0,1), (0,2), (1,1), (1,2), (2,2)
    std::vector<float> co6(size_t(H1) * size_t(W1) * 6u);
    parallel_rows(H1, n_threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const int ym = std::max(0, y - 1);
            const int yp = std::min(H1 - 1, y + 1);
            const float sy = (y > 0 && y + 1 < H1) ? 0.5f : 1.0f;
            const float* a_ym = sa.data() + size_t(ym) * size_t(W1) * 3u;
            const float* a_yp = sa.data() + size_t(yp) * size_t(W1) * 3u;
            const float* a_y0 = sa.data() + size_t(y) * size_t(W1) * 3u;
            const float* b_ym = sb.data() + size_t(ym) * size_t(W1) * 3u;
            const float* b_yp = sb.data() + size_t(yp) * size_t(W1) * 3u;
            const float* b_y0 = sb.data() + size_t(y) * size_t(W1) * 3u;
            float* drow = co6.data() + size_t(y) * size_t(W1) * 6u;

            for (int x = 0; x < W1; ++x) {
                const int xm = std::max(0, x - 1);
                const int xp = std::min(W1 - 1, x + 1);
                const float sx = (x > 0 && x + 1 < W1) ? 0.5f : 1.0f;

                float gya[3], gxa[3], gyb[3], gxb[3];
                for (int c = 0; c < 3; ++c) {
                    gya[c] = sy * (a_yp[x * 3 + c] - a_ym[x * 3 + c]);
                    gxa[c] = sx * (a_y0[xp * 3 + c] - a_y0[xm * 3 + c]);
                    gyb[c] = sy * (b_yp[x * 3 + c] - b_ym[x * 3 + c]);
                    gxb[c] = sx * (b_y0[xp * 3 + c] - b_y0[xm * 3 + c]);
                }

                int idx6 = 0;
                for (int j = 0; j < 3; ++j) {
                    for (int k = j; k < 3; ++k) {
                        drow[x * 6 + idx6] = 0.5f * (
                            gya[j] * gyb[k] + gxa[j] * gxb[k] +
                            gyb[j] * gya[k] + gxb[j] * gxa[k]);
                        ++idx6;
                    }
                }
            }
        }
    });

    gauss_reflect_strided<6>(co6.data(), scratch2.data(), H1, W1, 3, tsize, scratch1, ker, n_threads);

    }
    proj6_sub.resize(ns * 6u);
    purity_sub.resize(ns);
    parallel_rows(Hs, n_threads, [&](int ys0, int ys1) {
        for (int ys = ys0; ys < ys1; ++ys) {
            for (int xs = 0; xs < Ws; ++xs) {
                const size_t si = size_t(ys) * size_t(Ws) + size_t(xs);
                const float* m6 = scratch2.data() + si * 6u;
                const double mat[3][3] = {
                    {double(m6[0]), double(m6[1]), double(m6[2])},
                    {double(m6[1]), double(m6[3]), double(m6[4])},
                    {double(m6[2]), double(m6[4]), double(m6[5])},
                };
                double vals[3]{}, top[3]{};
                sym_eigen3x3(mat, vals, top);
                const double l1 = std::max(0.0, vals[2]);
                const double l2 = std::max(0.0, vals[1]);
                purity_sub[si] = float(clamp_v((l1 - l2) / std::max(1e-11, l1), 0.0, 1.0));
                float* p6 = proj6_sub.data() + si * 6u;
                p6[0] = float(top[0] * top[0]);
                p6[1] = float(top[0] * top[1]);
                p6[2] = float(top[0] * top[2]);
                p6[3] = float(top[1] * top[1]);
                p6[4] = float(top[1] * top[2]);
                p6[5] = float(top[2] * top[2]);
            }
        }
    });
}

#if defined(__aarch64__) && defined(HQ_FROZEN_M1_ARITHMETIC)
inline float32x4x3_t pk_load3(const float* p){
    float32x4x3_t out{};out=vld3q_lane_f32(p,out,0);out=vld3q_lane_f32(p+3,out,1);out=vld3q_lane_f32(p+6,out,2);return out;
}
inline void pk_store3(float* p,float32x4x3_t out){vst3q_lane_f32(p,out,0);vst3q_lane_f32(p+3,out,1);vst3q_lane_f32(p+6,out,2);}
struct PkTriplet{
    float32x4_t v[6],w;
    inline float32x4x3_t project(const float32x4x3_t& u) const {
        float32x4x3_t o{};const auto a=u.val[0],b=u.val[1],c=u.val[2];
        const auto p0=vfmaq_f32(vfmaq_f32(v[1]*b,v[0],a),v[2],c);
        const auto p1=vfmaq_f32(vfmaq_f32(v[3]*b,v[1],a),v[4],c);
        const auto p2=vfmaq_f32(vfmaq_f32(v[4]*b,v[2],a),v[5],c);
        o.val[0]=vfmsq_f32(a,w,p0);o.val[1]=vfmsq_f32(b,w,p1);o.val[2]=vfmsq_f32(c,w,p2);return o;
    }
};
template<class Fn>inline void pk_triplet_chart(int h,int w,int hs,int ws,const float* proj,const float* purity,int nt,Fn fn){
    const float step=1.f/3.f;
    parallel_rows(h,nt,[&](int l,int u){for(int y=l;y<u;++y){
        const float sy=std::min(float(y)*step,float(hs-1));const int yy=int(sy),yp=std::min(yy+1,hs-1);const float fy=sy-float(yy);
        for(int x=0;x<w;x+=3){
            // For the last 1 or 2 output sites, overlap a previously computed
            // triple. Original inputs are distinct from this pass's outputs.
            const int at=std::min(x,w-3);float32x4_t sx=vcvtq_f32_s32(int32x4_t{at,at+1,at+2,at+2})*step;
            sx=vminq_f32(sx,vdupq_n_f32(float(ws-1)));int32x4_t base=vcvtq_s32_f32(sx);int ix=base[0],xp=std::min(ix+1,ws-1);
            const auto fx=sx-vcvtq_f32_s32(base);const auto a=(1.f-fy)*(1.f-fx),b=(1.f-fy)*fx,c=fy*(1.f-fx),d=fy*fx;
            const int q00=yy*ws+ix,q01=yy*ws+xp,q10=yp*ws+ix,q11=yp*ws+xp;
            auto mix=[&](const float* p,int k){
                if(vminvq_s32(base)==vmaxvq_s32(base)){
                    return vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(b*p[k*q01],a,p[k*q00]),c,p[k*q10]),d,p[k*q11]);}
                float32x4_t z{};for(int i=0;i<4;++i){
                    const int p0=yy*ws+base[i],p1=yy*ws+std::min(base[i]+1,ws-1),p2=yp*ws+base[i],p3=yp*ws+std::min(base[i]+1,ws-1);
                    z[i]=std::fma(d[i],p[k*p3],std::fma(c[i],p[k*p2],std::fma(a[i],p[k*p0],b[i]*p[k*p1])));}
                return z;
            };
            PkTriplet v;v.w=mix(purity,1);for(int i=0;i<6;++i)v.v[i]=mix(proj+i,6);
            fn((size_t(y)*w+at)*3,v);
        }
    }});
}
#endif

// Apply v_out = v_in - purity_chart * (P_chart * v_in) on grid (H, W) with scale (1 or 2)
inline void subtract_tangent_projection(
    const float* v_in, float* v_out, int H, int W, int scale,
    const float* proj6_sub, const float* purity_sub, int Hs, int Ws, int n_threads
) {
#if defined(__aarch64__) && defined(HQ_FROZEN_M1_ARITHMETIC)
    if(scale==1&&v_in!=v_out&&W<65536&&H<65536&&W>=16&&size_t(Hs)*Ws<=size_t(INT32_MAX)/6){pk_triplet_chart(H,W,Hs,Ws,proj6_sub,purity_sub,n_threads,
        [&](size_t i,const PkTriplet& c){
            auto src=pk_load3(v_in+i);auto out=c.project(src);
            pk_store3(v_out+i,out);
        });return;}
#endif
    const float inv_step = 1.0f / float(3 * scale);
    parallel_rows(H, n_threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const float sy = float(y) * inv_step;
            const float* __restrict srow = v_in + size_t(y) * size_t(W) * 3u;
            float* __restrict drow = v_out + size_t(y) * size_t(W) * 3u;
            for (int x = 0; x < W; ++x) {
                const float sx = float(x) * inv_step;
                float pur[1], p6[6];
                bilerp_replicate_pixel<1>(purity_sub, Hs, Ws, sy, sx, pur);
                bilerp_replicate_pixel<6>(proj6_sub, Hs, Ws, sy, sx, p6);
                const float v0 = srow[x * 3 + 0];
                const float v1 = srow[x * 3 + 1];
                const float v2 = srow[x * 3 + 2];
                const float pv0 = p6[0] * v0 + p6[1] * v1 + p6[2] * v2;
                const float pv1 = p6[1] * v0 + p6[3] * v1 + p6[4] * v2;
                const float pv2 = p6[2] * v0 + p6[4] * v1 + p6[5] * v2;
                const float pw = pur[0];
                drow[x * 3 + 0] = v0 - pw * pv0;
                drow[x * 3 + 1] = v1 - pw * pv1;
                drow[x * 3 + 2] = v2 - pw * pv2;
            }
        }
    });
}

// Each interpolated tangent matrix is used at the exact same site, with
// the same H4 weights and contracted dot products, independent of input.
inline void mf_folds_projection(const float* a,const float* b,const float* pa,const float* pb,
                  const float* m,const float* pm,float* orth,float* diff2,float* prod,
                  const float* proj,const float* purity,int hs,int ws,int h,int w,int scale,int nt){
#if defined(__aarch64__) && defined(HQ_FROZEN_M1_ARITHMETIC)
    if(scale==1&&w<65536&&h<65536&&w>=16&&size_t(hs)*ws<=size_t(INT32_MAX)/6){pk_triplet_chart(h,w,hs,ws,proj,purity,nt,
        [&](size_t i,const PkTriplet& c){
            auto field=[&](const float* in,const float* smooth){auto u=pk_load3(in+i),v=pk_load3(smooth+i);
                for(int k=0;k<3;++k)u.val[k]-=v.val[k];return c.project(u);};
            const auto f0=field(a,pa),f1=field(b,pb);float32x4x3_t d{},pr{};
            for(int k=0;k<3;++k){auto df=.5f*(f0.val[k]-f1.val[k]);d.val[k]=df*df;pr.val[k]=f0.val[k]*f1.val[k];}
            pk_store3(diff2+i,d);pk_store3(prod+i,pr);pk_store3(orth+i,field(m,pm));
        });return;}
#endif
    const float step=1.f/3.f;
    parallel_rows(h,nt,[&](int l,int u){
        for(int y=l;y<u;++y)for(int x=0;x<w;++x){
            float sy=float(y)*step,sx=float(x)*step;
            float pw[1],p[6];bilerp_replicate_pixel<1>(purity,hs,ws,sy,sx,pw);bilerp_replicate_pixel<6>(proj,hs,ws,sy,sx,p);
            size_t i=(size_t(y)*w+x)*3;
            auto field=[&](const float* orig,const float* surf,float* dst){
                const float v0=orig[i]-surf[i],v1=orig[i+1]-surf[i+1],v2=orig[i+2]-surf[i+2];
                const float pv0=p[0]*v0+p[1]*v1+p[2]*v2;
                const float pv1=p[1]*v0+p[3]*v1+p[4]*v2;
                const float pv2=p[2]*v0+p[4]*v1+p[5]*v2;
                dst[0]=v0-pw[0]*pv0;dst[1]=v1-pw[0]*pv1;dst[2]=v2-pw[0]*pv2;
            };
            float f0[3],f1[3];
            field(a,pa,f0);field(b,pb,f1);
            for(int j=0;j<3;++j){const float df=.5f*(f0[j]-f1[j]);diff2[i+j]=df*df;prod[i+j]=f0[j]*f1[j];}
            if(scale==1)field(m,pm,orth+i);
        }
    });
}

// 4-phase 8-tap Lanczos4 weights for Q=4 upsampling (0.0, 0.25, 0.50, 0.75)
struct Lanczos4Phases {
    float w[4][8]{};
    Lanczos4Phases() noexcept {
        for (int p = 0; p < 4; ++p) {
            const double frac = 0.25 * double(p);
            if (frac <= 1e-12) {
                for (int k = 0; k < 8; ++k) w[p][k] = (k == 3) ? 1.0f : 0.0f;
                continue;
            }
            double wd[8]{}, sum = 0.0;
            for (int k = 0; k < 8; ++k) {
                const double d = frac - double(k - 3);
                if (std::fabs(d) < 1e-12) {
                    wd[k] = 1.0;
                } else if (std::fabs(d) >= 4.0) {
                    wd[k] = 0.0;
                } else {
                    const double pd = kPi * d;
                    const double pd4 = 0.25 * pd;
                    wd[k] = (std::sin(pd) * std::sin(pd4)) / (pd * pd4);
                }
                sum += wd[k];
            }
            for (int k = 0; k < 8; ++k) w[p][k] = float(wd[k] / sum);
        }
    }
};

inline const Lanczos4Phases& lanczos4_q4() noexcept {
    static const Lanczos4Phases lp{};
    return lp;
}

// Separable 4x Lanczos4 upsampling: exact match to cv2.remap(src, x*0.25, y*0.25, INTER_LANCZOS4, BORDER_REFLECT_101)
inline void upsample_lanczos4_q4_1ch(
    const float* src, int H1, int W1, std::vector<float>& dst_q,
    std::vector<float>& tmp_hwq, int n_threads
) {
    const int Hq = H1 * 4, Wq = W1 * 4;
    dst_q.resize(size_t(Hq) * size_t(Wq));
    tmp_hwq.resize(size_t(H1) * size_t(Wq));
    const auto& lp = lanczos4_q4();

    parallel_rows(H1, n_threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const float* __restrict srow = src + size_t(y) * size_t(W1);
            float* __restrict trow = tmp_hwq.data() + size_t(y) * size_t(Wq);
            for (int xq = 0; xq < Wq; ++xq) {
                const int x0 = xq >> 2;
                const int ph = xq & 3;
                if (ph == 0) {
                    trow[xq] = srow[idx_reflect101(x0, W1)];
                } else {
                    const float* kw = lp.w[ph];
                    float acc = 0.0f;
                    if (x0 >= 3 && x0 + 4 < W1) {
                        for (int k = 0; k < 8; ++k) acc += kw[k] * srow[x0 + k - 3];
                    } else {
                        for (int k = 0; k < 8; ++k) acc += kw[k] * srow[idx_reflect101(x0 + k - 3, W1)];
                    }
                    trow[xq] = acc;
                }
            }
        }
    });

    parallel_rows(Hq, n_threads, [&](int yq0, int yq1) {
        for (int yq = yq0; yq < yq1; ++yq) {
            const int y0 = yq >> 2;
            const int ph = yq & 3;
            float* __restrict drow = dst_q.data() + size_t(yq) * size_t(Wq);
            if (ph == 0) {
                const float* __restrict srow = tmp_hwq.data() + size_t(idx_reflect101(y0, H1)) * size_t(Wq);
                std::memcpy(drow, srow, size_t(Wq) * sizeof(float));
            } else {
                const float* kw = lp.w[ph];
                const float* rows8[8];
                for (int k = 0; k < 8; ++k) {
                    rows8[k] = tmp_hwq.data() + size_t(idx_reflect101(y0 + k - 3, H1)) * size_t(Wq);
                }
                for (int xq = 0; xq < Wq; ++xq) {
                    float acc = 0.0f;
                    for (int k = 0; k < 8; ++k) acc += kw[k] * rows8[k][xq];
                    drow[xq] = acc;
                }
            }
        }
    });
}

// 9x9 morphological dilation on float map [H * W] via separable 1D max filters
inline void dilate_9x9(const float* src, float* dst, int H, int W, std::vector<float>& tmp, int n_threads) {
    tmp.resize(size_t(H) * size_t(W));
    parallel_rows(H, n_threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const float* __restrict srow = src + size_t(y) * size_t(W);
            float* __restrict trow = tmp.data() + size_t(y) * size_t(W);
            for (int x = 0; x < W; ++x) {
                const int x0 = std::max(0, x - 4);
                const int x1 = std::min(W - 1, x + 4);
                float mv = srow[x0];
                for (int xx = x0 + 1; xx <= x1; ++xx) mv = std::max(mv, srow[xx]);
                trow[x] = mv;
            }
        }
    });
    parallel_rows(H, n_threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const int r0 = std::max(0, y - 4);
            const int r1 = std::min(H - 1, y + 4);
            float* __restrict drow = dst + size_t(y) * size_t(W);
            std::memcpy(drow, tmp.data() + size_t(r0) * size_t(W), size_t(W) * sizeof(float));
            for (int r = r0 + 1; r <= r1; ++r) {
                const float* __restrict trow = tmp.data() + size_t(r) * size_t(W);
                for (int x = 0; x < W; ++x) drow[x] = std::max(drow[x], trow[x]);
            }
        }
    });
}

// SPD Cholesky solver for N x N system (N <= 8)
template <int N>
inline bool cholesky_factor(const double A[N][N], double L[N][N]) noexcept {
    std::memset(L, 0, sizeof(double) * N * N);
    const double diag_ref = std::max(1e-30, A[0][0]);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            if (i == j) {
                if (!(s > 1e-13 * diag_ref)) return false;
                L[i][i] = std::sqrt(s);
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    return true;
}

template <int N>
inline void cholesky_solve(const double L[N][N], const double b[N], double x[N]) noexcept {
    double y[N]{};
    for (int i = 0; i < N; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }
    for (int i = N - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < N; ++k) s -= L[k][i] * x[k];
        x[i] = s / L[i][i];
    }
}

struct HalfRegressionFit {
    double amp = 0.0;
    double old_amp = 0.0;
    double se = 0.0;
    int n_obs = 0;
};

// Regress [1, dx/L, dy/L, (dx/L)^2, (dy/L)^2, dx*dy/L^2, g_guide, template_r] on unbinned raw detector sites
    struct PkObservation {
        double p[6];
        double g_raw;
        double c_prior;
        float rx,ry;
        double tmpl;
        double val;
        double q;
    };


struct PkSaved{const std::vector<PkObservation>* obs=nullptr;double g_scale;double L[8][8];};
inline double pk_prior_amplitude(const PkSaved& s,const float* rgb,int h,int w,int scale,int ch){
    double rr[8]{},old[8]{};
#if defined(__aarch64__) && defined(__ARM_NEON)
    float64x2_t rhs[4]{};
    for(const auto& o:*s.obs){
        float sample[3];bilerp_replicate_pixel<3>(rgb,h,w,o.ry*float(scale),o.rx*float(scale),sample);
        for(int j=0;j<3;++j){auto qp=vmulq_n_f64(vld1q_f64(o.p+2*j),o.q);
            rhs[j]=vfmaq_n_f64(rhs[j],qp,double(sample[ch]));}
        const auto qp=float64x2_t{o.g_raw*s.g_scale,o.tmpl}*o.q;
        rhs[3]=vfmaq_n_f64(rhs[3],qp,double(sample[ch]));
    }
    for(int j=0;j<4;++j)vst1q_f64(rr+2*j,rhs[j]);
#else
    for(const auto& o:*s.obs){
        float sample[3];bilerp_replicate_pixel<3>(rgb,h,w,o.ry*float(scale),o.rx*float(scale),sample);
        const double sv=double(sample[ch]);
        for(int j=0;j<6;++j)rr[j]=std::fma(o.p[j]*o.q,sv,rr[j]);
        rr[6]=std::fma(o.g_raw*s.g_scale*o.q,sv,rr[6]);
        rr[7]=std::fma(o.tmpl*o.q,sv,rr[7]);
    }
#endif
    cholesky_solve<8>(s.L,rr,old);return old[7];
}

template<bool with_prior=true>
inline bool regress_raw_rb_half(
    const RawRbSubgridBank& bank, int half_j, int ch,
    const float* master_hwc3, int Ho, int Wo, int scale,
    float x0, float y0, int kind_r, HalfRegressionFit& out_fit, double required_sign=0.,const HalfRegressionFit* prior=nullptr,float peak=0.f,float null_peak=0.f,PkSaved* saved=nullptr
) {
    if (half_j < 0 || half_j > 1 || (ch != 0 && ch != 2)) return false;
    const int rb_idx = (ch == 0) ? 0 : 1;
    const int kk = clamp_v(kind_r, 0, 2);
    const double r_w = kPeakRadii[size_t(kk)];
    const double rad = std::max(7.0, 4.5 * r_w);
    const double rad2 = rad * rad;
    const double sig_t = std::max(4.0, 2.6 * r_w);
    const double inv2_sigt2 = 0.5 / (sig_t * sig_t);
    const double inv2_rw2 = 0.5 / (r_w * r_w);
    const double L_poly = std::max(6.0, 3.5 * r_w);
    const double inv_L = 1.0 / L_poly;

    struct FixedAtom {double q,t,p[6];};
    constexpr int L=18,S=2*L+1;
    static const auto tables=[]{
        std::array<std::array<FixedAtom,S*S>,3> out{};
        for(int v=0;v<3;v++){const double rw=kPeakRadii[v],st=std::max(4.,2.6*rw),kt=.5/(st*st),kr=.5/(rw*rw);
            const double il=1./std::max(6.,3.5*rw);
            for(int y=-L;y<=L;y++)for(int x=-L;x<=L;x++){
                const double dx=.5*x,dy=.5*y,d2=dx*dx+dy*dy,ux=dx*il,uy=dy*il;
                out[v][(y+L)*S+x+L]={std::exp(-d2*kt),std::exp(-d2*kr),{1.,ux,uy,ux*ux,uy*uy,ux*uy}};
            }}
        return out;
    }();
    const int tx0 = clamp_v(int(std::floor((double(x0) - rad) / double(RawRbSubgridBank::kTile))), 0, bank.nt_x - 1);
    const int tx1 = clamp_v(int(std::floor((double(x0) + rad) / double(RawRbSubgridBank::kTile))), 0, bank.nt_x - 1);
    const int ty0 = clamp_v(int(std::floor((double(y0) - rad) / double(RawRbSubgridBank::kTile))), 0, bank.nt_y - 1);
    const int ty1 = clamp_v(int(std::floor((double(y0) + rad) / double(RawRbSubgridBank::kTile))), 0, bank.nt_y - 1);

    const auto& offs = bank.tile_offsets[size_t(half_j)][size_t(rb_idx)];
    const auto& samps = bank.samples[size_t(half_j)][size_t(rb_idx)];
    if (offs.empty() || samps.empty()) return false;
    struct PkSite{uint32_t stamp;double q,t,p[6];float y,x,g,colour;};
    constexpr int PKS=21;
    struct PkWork{uint32_t age=0;PkSite grid[PKS*PKS]{};};
    static thread_local PkWork work;
    if(++work.age==0){for(auto& v:work.grid)v.stamp=0;++work.age;}
    const int xc=int(std::floor(x0)),yc=int(std::floor(y0));
    const uint32_t first_site=offs[size_t(ty0)*bank.nt_x+tx0];
    const bool can_cache=first_site<samps.size() && samps[first_site].rx==std::trunc(samps[first_site].rx) &&
        samps[first_site].ry==std::trunc(samps[first_site].ry);


    using LocalObs=PkObservation;
    static thread_local std::vector<LocalObs> group[2];
    auto& obs=group[half_j];
    obs.clear();if(obs.capacity()<256u)obs.reserve(256u);

    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            const size_t tid = size_t(ty) * size_t(bank.nt_x) + size_t(tx);
            const uint32_t beg = offs[tid], end = offs[tid + 1u];
            for (uint32_t i = beg; i < end; ++i) {
                const RawRbSample& s = samps[i];
                const double dx = double(s.rx) - double(x0);
                const double dy = double(s.ry) - double(y0);
                const double d2 = dx * dx + dy * dy;
                if (d2 > rad2) continue;
                PkSite* entry=nullptr;
                if(can_cache && s.rx==std::trunc(s.rx) && s.ry==std::trunc(s.ry)){
                    const int ix=int(s.rx)-xc+10,iy=int(s.ry)-yc+10;
                    if(unsigned(ix)<PKS && unsigned(iy)<PKS)entry=work.grid+iy*PKS+ix;
                    if(entry&&entry->stamp==work.age&&std::bit_cast<uint32_t>(s.rx)==std::bit_cast<uint32_t>(entry->x)&&
                       std::bit_cast<uint32_t>(s.ry)==std::bit_cast<uint32_t>(entry->y)){
                        const double q=double(s.wt)*entry->q;if(!(q>1.e-10))continue;
                        LocalObs lo;std::copy_n(entry->p,6,lo.p);lo.rx=s.rx;lo.ry=s.ry;lo.g_raw=entry->g;
                        lo.c_prior=entry->colour;lo.tmpl=entry->t;lo.val=s.val;lo.q=q;obs.push_back(lo);continue;
                    }
                }
                const int hx=int(2.*dx),hy=int(2.*dy);
                const auto* atom=2.*dx==hx && 2.*dy==hy && std::abs(hx)<=L && std::abs(hy)<=L ? &tables[kk][(hy+L)*S+hx+L] : nullptr;
                const double qp=atom?atom->q:std::exp(-d2*inv2_sigt2);const double q=double(s.wt)*qp;
                if (!(q > 1e-10)) continue;

                float rgb_m[3];
                bilerp_replicate_pixel<3>(
                    master_hwc3, Ho, Wo,
                    s.ry * float(scale), s.rx * float(scale), rgb_m);

                const double ux = dx * inv_L;
                const double uy = dy * inv_L;
                LocalObs lo;
                if(atom)std::copy_n(atom->p,6,lo.p);else{
                lo.p[0] = 1.0;
                lo.p[1] = ux;
                lo.p[2] = uy;
                lo.p[3] = ux * ux;
                lo.p[4] = uy * uy;
                lo.p[5] = ux * uy;
                }
                lo.rx=s.rx;lo.ry=s.ry;
                lo.g_raw = double(rgb_m[1]);
                if constexpr(with_prior)lo.c_prior = double(rgb_m[ch]);else lo.c_prior=0.;
                lo.tmpl = atom?atom->t:std::exp(-d2 * inv2_rw2);
                lo.val = double(s.val);
                lo.q = q;
                if(entry){entry->x=s.rx;entry->y=s.ry;entry->q=qp;entry->t=lo.tmpl;entry->g=rgb_m[1];
                    if constexpr(with_prior)entry->colour=rgb_m[ch];else entry->colour=0.f;
                    std::copy_n(lo.p,6,entry->p);entry->stamp=work.age;}
                obs.push_back(lo);
            }
        }
    }

    if (obs.size() < 16u) return false;

    // Step 1: Orthogonalize sampled green guide against [1, dx/L, dy/L, (dx/L)^2, (dy/L)^2, dx*dy/L^2]
    double Gp[6][6]{}, bp_g[6]{};
    double q_sum = 0.0;
    double raw_s[6]{}, ts_s[6]{}, old_s[6]{};
    double t7=0.,r7=0.,o7=0.;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float64x2_t h01{},h02{},h04{},h12{},h14{},h22{},h24{},h34{},h44{},bg[3]{},raw[3]{},ts[3]{},old[3]{};
    double h11=0.,h33=0.,h55=0.;
    for(const auto& o:obs){
        const auto p0=vld1q_f64(o.p),p2=vld1q_f64(o.p+2),p4=vld1q_f64(o.p+4);
        const auto q0=p0*o.q,q2=p2*o.q,q4=p4*o.q;
        q_sum+=o.q;
        h01=vfmaq_n_f64(h01,p0,q0[0]);h11=std::fma(q0[1],p0[1],h11);
        h02=vfmaq_n_f64(h02,p2,q0[0]);h12=vfmaq_n_f64(h12,p2,q0[1]);h22=vfmaq_n_f64(h22,p2,q2[0]);h33=std::fma(q2[1],p2[1],h33);
        h04=vfmaq_n_f64(h04,p4,q0[0]);h14=vfmaq_n_f64(h14,p4,q0[1]);
        h24=vfmaq_n_f64(h24,p4,q2[0]);h34=vfmaq_n_f64(h34,p4,q2[1]);h44=vfmaq_n_f64(h44,p4,q4[0]);h55=std::fma(q4[1],p4[1],h55);
        bg[0]=vfmaq_n_f64(bg[0],q0,o.g_raw);bg[1]=vfmaq_n_f64(bg[1],q2,o.g_raw);bg[2]=vfmaq_n_f64(bg[2],q4,o.g_raw);
        raw[0]=vfmaq_n_f64(raw[0],q0,o.val);raw[1]=vfmaq_n_f64(raw[1],q2,o.val);raw[2]=vfmaq_n_f64(raw[2],q4,o.val);
        ts[0]=vfmaq_n_f64(ts[0],q0,o.tmpl);ts[1]=vfmaq_n_f64(ts[1],q2,o.tmpl);ts[2]=vfmaq_n_f64(ts[2],q4,o.tmpl);
        const double qt=o.q*o.tmpl;t7=std::fma(qt,o.tmpl,t7);r7=std::fma(qt,o.val,r7);
        if constexpr(with_prior){old[0]=vfmaq_n_f64(old[0],q0,o.c_prior);old[1]=vfmaq_n_f64(old[1],q2,o.c_prior);
            old[2]=vfmaq_n_f64(old[2],q4,o.c_prior);o7=std::fma(qt,o.c_prior,o7);}
    }
    vst1q_f64(Gp[0],h01);Gp[1][1]=h11;vst1q_f64(Gp[0]+2,h02);vst1q_f64(Gp[1]+2,h12);vst1q_f64(Gp[2]+2,h22);Gp[3][3]=h33;
    vst1q_f64(Gp[0]+4,h04);vst1q_f64(Gp[1]+4,h14);vst1q_f64(Gp[2]+4,h24);vst1q_f64(Gp[3]+4,h34);vst1q_f64(Gp[4]+4,h44);Gp[5][5]=h55;
    for(int k=0;k<3;++k){vst1q_f64(bp_g+2*k,bg[k]);vst1q_f64(raw_s+2*k,raw[k]);vst1q_f64(ts_s+2*k,ts[k]);if constexpr(with_prior)vst1q_f64(old_s+2*k,old[k]);}
#else
    for(const auto& o:obs){
        q_sum+=o.q;
        for(int a=0;a<6;++a){
            const double qa=o.p[a]*o.q;
            for(int b=a;b<6;++b)Gp[a][b]=std::fma(qa,o.p[b],Gp[a][b]);
            bp_g[a]=std::fma(qa,o.g_raw,bp_g[a]);
            raw_s[a]=std::fma(qa,o.val,raw_s[a]);
            ts_s[a]=std::fma(qa,o.tmpl,ts_s[a]);
            if constexpr(with_prior)old_s[a]=std::fma(qa,o.c_prior,old_s[a]);
        }
        const double qt=o.q*o.tmpl;t7=std::fma(qt,o.tmpl,t7);r7=std::fma(qt,o.val,r7);
        if constexpr(with_prior)o7=std::fma(qt,o.c_prior,o7);
    }
#endif

    if (q_sum < 6.0) return false;
    double saved_poly[6][6];
    std::memcpy(saved_poly,Gp,sizeof(saved_poly));
    for (int a = 0; a < 6; ++a) {
        Gp[a][a] += 1e-7 * q_sum;
        for (int b = 0; b < a; ++b) Gp[a][b] = Gp[b][a];
    }

    double Lp[6][6]{}, coeff_g[6]{};
    const bool ok6 = cholesky_factor<6>(Gp, Lp);
    if (ok6) cholesky_solve<6>(Lp, bp_g, coeff_g);

    double g_orth_sq = 0.0;
    for (auto& o : obs) {
        double gp = 0.0;
        if (ok6) {
            for (int a = 0; a < 6; ++a) gp += coeff_g[a] * o.p[a];
        }
        o.g_raw -= gp;
        g_orth_sq += o.q * o.g_raw * o.g_raw;
    }
    const double g_scale = 1.0 / std::max(2e-4, std::sqrt(g_orth_sq / q_sum));

    // Step 2: Regularized 8x8 Cholesky normal equations on [poly6, g_guide, template_r]
    double G8[8][8]{}, rhs_v[8]{}, rhs_old[8]{};
    for(int a=0;a<6;++a) for(int b=a;b<6;++b)G8[a][b]=saved_poly[a][b];
    double cross_s[6]{}, rr6=0., old6=0., g66=0., g67=0.;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float64x2_t cross[3]{};
    for(const auto& o:obs){const double g=o.g_raw*g_scale,qt=o.q*g;
        for(int k=0;k<3;++k){const auto qp=vld1q_f64(o.p+2*k)*o.q;cross[k]=vfmaq_n_f64(cross[k],qp,g);}
        rr6=std::fma(qt,o.val,rr6);g66=std::fma(qt,g,g66);g67=std::fma(qt,o.tmpl,g67);
        if constexpr(with_prior)old6=std::fma(qt,o.c_prior,old6);
    }
    for(int k=0;k<3;++k)vst1q_f64(cross_s+2*k,cross[k]);
#else
    for(const auto& o:obs){const double g=o.g_raw*g_scale,qt=o.q*g;
        for(int a=0;a<6;++a)cross_s[a]=std::fma(o.p[a]*o.q,g,cross_s[a]);
        rr6=std::fma(qt,o.val,rr6);g66=std::fma(qt,g,g66);g67=std::fma(qt,o.tmpl,g67);
        if constexpr(with_prior)old6=std::fma(qt,o.c_prior,old6);
    }
#endif
    for(int a=0;a<6;++a){
        rhs_v[a]=raw_s[a];if constexpr(with_prior)rhs_old[a]=old_s[a];
        G8[a][6]=cross_s[a];G8[a][7]=ts_s[a];
    }
    rhs_v[6]=rr6;rhs_v[7]=r7;G8[6][6]=g66;G8[6][7]=g67;G8[7][7]=t7;
    if constexpr(with_prior){rhs_old[6]=old6;rhs_old[7]=o7;}

    if (G8[0][0] < 6.0) return false;

    G8[6][6] += 0.02 * G8[0][0];
    for (int a = 0; a < 8; ++a) {
        G8[a][a] += 1e-8 * G8[0][0];
        for (int b = 0; b < a; ++b) G8[a][b] = G8[b][a];
    }

    double L8[8][8]{};
    if (!cholesky_factor<8>(G8, L8)) return false;

    double beta_v[8]{}, beta_old[8]{}, e7[8]{0, 0, 0, 0, 0, 0, 0, 1.0}, inv_e7[8]{};
    cholesky_solve<8>(L8, rhs_v, beta_v);
    if(required_sign!=0. && !(beta_v[7]*required_sign>0.))return false;
    if constexpr(with_prior)cholesky_solve<8>(L8, rhs_old, beta_old);
    cholesky_solve<8>(L8, e7, inv_e7);

    size_t seen=0;
    const double cnt=double(obs.size()),df=cnt/std::max(4.,cnt-8.);
    const double denom=std::max(1.e-12,q_sum*std::max(4.,cnt-8.)/cnt);
    double sum_ell2 = 0.0, sum_ell2_e2 = 0.0, sum_q_e2 = 0.0;
    for (const auto& o : obs) {
        const double xrow[8] = {
            o.p[0], o.p[1], o.p[2], o.p[3], o.p[4], o.p[5],
            o.g_raw * g_scale, o.tmpl
        };
        double fit_v = 0.0, h_i = 0.0;
        for (int a = 0; a < 8; ++a) {
            fit_v += xrow[a] * beta_v[a];
            h_i += xrow[a] * inv_e7[a];
        }
        const double res = o.val - fit_v;
        const double ell = o.q * h_i;
        sum_ell2 += ell * ell;
        sum_ell2_e2 += (ell * res) * (ell * res);
        sum_q_e2 += o.q * res * res;
        if constexpr(!with_prior)if(++seen%16==0 && required_sign!=0.){
            const double min_se=std::sqrt(std::max({1.e-12,df*sum_ell2_e2,(sum_q_e2/denom)*sum_ell2}));
            if((required_sign*beta_v[7])/min_se<2.70)return false;
            if(prior){
                const double lower=prior->se*prior->se+min_se*min_se;
                const double upper=(prior->amp*required_sign+beta_v[7]*required_sign)/std::sqrt(lower);
                if(upper<4.65 || .5*(double(peak)+upper)<std::max(4.92,1.06*double(null_peak)) ||
                   !(std::fma(prior->amp,beta_v[7],-lower)>0.))return false;
            }
        }
    }

    const double n_d = double(obs.size());
    const double dof_scale = n_d / std::max(4.0, n_d - 8.0);
    const double var_hc = dof_scale * sum_ell2_e2;
    const double s2_ols = sum_q_e2 / std::max(1e-12, q_sum * std::max(4.0, n_d - 8.0) / n_d);
    const double var_ols = s2_ols * sum_ell2;

    if(saved){saved->obs=&obs;saved->g_scale=g_scale;std::memcpy(saved->L,L8,sizeof(L8));}
    out_fit.amp = beta_v[7];
    out_fit.old_amp = beta_old[7];
    out_fit.se = std::sqrt(std::max({1e-12, var_hc, var_ols}));
    out_fit.n_obs = int(obs.size());
    return std::isfinite(out_fit.amp) && std::isfinite(out_fit.old_amp) && std::isfinite(out_fit.se);
}

// Reconstruct 1x RGB image from Q=4 subgrid (mass_q, signal_q) via normalized local-linear regression (sharp_physical::lattice)
inline void lattice_1x_from_subgrid(
    const float* mass_q, const float* sig_q, int H1, int W1, double sigma,
    std::vector<float>& out_hwc3, int n_threads
) {
    const int Hq = H1 * 4, Wq = W1 * 4;
    out_hwc3.assign(size_t(H1) * size_t(W1) * 3u, 0.0f);
    if (H1 <= 0 || W1 <= 0) return;

    const int rad = std::max(1, int(std::ceil(3.5 * sigma * 4.0)));
    const int klen = 2 * rad + 1;
    std::vector<float> kg(static_cast<size_t>(klen)), kt(static_cast<size_t>(klen)), ku(static_cast<size_t>(klen));
    for (int i = -rad; i <= rad; ++i) {
        const double pos = 0.25 * double(i);
        const double g = std::exp(-0.5 * (pos / sigma) * (pos / sigma));
        kg[size_t(i + rad)] = float(g);
        kt[size_t(i + rad)] = float(g * pos);
        ku[size_t(i + rad)] = float(g * pos * pos);
    }

    // Horizontal pass ONLY on 4x-strided columns xq = 4*x (1x native centres), storing [s, v, mx, cx, vx] per channel -> 6 scalars: s, mx, vx per ch & v, cx per ch -> 6*3 = 18? Simpler: 3 moments (g, t, u) of (m, z) -> 5 values per channel [mg, mt, mu, zg, zt] = 15 floats!
    constexpr int F = 15;
    std::vector<float> hbuf(size_t(Hq) * size_t(W1) * size_t(F), 0.0f);
    parallel_rows(Hq, n_threads, [&](int yq0, int yq1) {
        for (int yq = yq0; yq < yq1; ++yq) {
            const float* __restrict mrow = mass_q + size_t(yq) * size_t(Wq) * 3u;
            const float* __restrict zrow = sig_q + size_t(yq) * size_t(Wq) * 3u;
            float* __restrict drow = hbuf.data() + size_t(yq) * size_t(W1) * size_t(F);
            for (int x = 0; x < W1; ++x) {
                const int xq = x * 4;
                float acc[F]{};
                for (int k = -rad; k <= rad; ++k) {
                    const int xx = idx_reflect101(xq + k, Wq);
                    const float wg = kg[size_t(k + rad)];
                    const float wt = kt[size_t(k + rad)];
                    const float wu = ku[size_t(k + rad)];
                    const float* mp = mrow + size_t(xx) * 3u;
                    const float* zp = zrow + size_t(xx) * 3u;
                    for (int c = 0; c < 3; ++c) {
                        const float m = mp[c], z = zp[c];
                        acc[c * 5 + 0] += wg * m;
                        acc[c * 5 + 1] += wt * m;
                        acc[c * 5 + 2] += wu * m;
                        acc[c * 5 + 3] += wg * z;
                        acc[c * 5 + 4] += wt * z;
                    }
                }
                std::memcpy(drow + size_t(x) * size_t(F), acc, sizeof(acc));
            }
        }
    });

    const float reg_v = float(0.035 * sigma * sigma);
    parallel_rows(H1, n_threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const int yq = y * 4;
            float* __restrict out_row = out_hwc3.data() + size_t(y) * size_t(W1) * 3u;
            for (int x = 0; x < W1; ++x) {
                float s_c[3]{}, mx_c[3]{}, my_c[3]{}, vx_c[3]{}, vy_c[3]{}, xy_c[3]{};
                float v_c[3]{}, zx_c[3]{}, zy_c[3]{};
                for (int k = -rad; k <= rad; ++k) {
                    const int yy = idx_reflect101(yq + k, Hq);
                    const float wg = kg[size_t(k + rad)];
                    const float wt = kt[size_t(k + rad)];
                    const float wu = ku[size_t(k + rad)];
                    const float* hp = hbuf.data() + (size_t(yy) * size_t(W1) + size_t(x)) * size_t(F);
                    for (int c = 0; c < 3; ++c) {
                        const float mg = hp[c * 5 + 0], mt = hp[c * 5 + 1], mu = hp[c * 5 + 2];
                        const float zg = hp[c * 5 + 3], zt = hp[c * 5 + 4];
                        s_c[c]  += wg * mg;
                        mx_c[c] += wg * mt;
                        my_c[c] += wt * mg;
                        vx_c[c] += wg * mu;
                        vy_c[c] += wu * mg;
                        xy_c[c] += wt * mt;
                        v_c[c]  += wg * zg;
                        zx_c[c] += wg * zt;
                        zy_c[c] += wt * zg;
                    }
                }
                for (int c = 0; c < 3; ++c) {
                    const float den = std::max(1e-8f, s_c[c]);
                    const float mean = v_c[c] / den;
                    if (s_c[c] <= 0.025f) {
                        out_row[x * 3 + c] = mean;
                        continue;
                    }
                    const float mx = mx_c[c] / den;
                    const float my = my_c[c] / den;
                    const float cx = zx_c[c] / den - mean * mx;
                    const float cy = zy_c[c] / den - mean * my;
                    const float vx = vx_c[c] / den - mx * mx + reg_v;
                    const float vy = vy_c[c] / den - my * my + reg_v;
                    const float xy = xy_c[c] / den - mx * my;
                    const float det = std::max(1e-10f, vx * vy - xy * xy);
                    out_row[x * 3 + c] = mean - (mx * (vy * cx - xy * cy) + my * (vx * cy - xy * cx)) / det;
                }
            }
        }
    });
}

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(HQ_FROZEN_M1_ARITHMETIC)
// H4's local plane fit is two ordered single-precision convolutions. A
// missing Q4 cell is *positive* zero. Keep the sign of every skipped FMA:
// fma(+0,negative,z) is z and fma(+0,positive,z) is z+(+0).
extern "C" bool photon_lattice_band(const void*, const size_t*, int,int,const float*,const float*,const float*,float,int,float*);
inline void mf_lattice_rows(const RawRbSubgridBank& bank,int fold,int h,int w,
                           const std::vector<float>& g,const std::vector<float>& t,
                           const std::vector<float>& u,float reg,float* out,int nt) {
    constexpr int R=11,K=2*R+1,B=128,P=B+8;
    const int wq=4*w,hq=4*h,nx=(w+B-1)/B;
    const RawRbSubgridBank::RowList* ls[3]={&bank.rb_rows[fold][0],&bank.green_rows[fold],&bank.rb_rows[fold][1]};
    const float32x4_t z=vdupq_n_f32(0.f);
    if(size_t(h)*w>=65536){
        int active=0;for(int y=1;y<4*h;++y)if((y&3) && ls[1]->offsets[y+1]!=ls[1]->offsets[y])++active;
        bool used=active>h;
        for(int c=0;c<3&&used;c++)used=photon_lattice_band(ls[c]->cells.data(),ls[c]->offsets.data(),h,w,g.data(),t.data(),u.data(),reg,c,out);
        if(used){if(std::getenv("MANIFOLD_TIMES"))std::fprintf(stderr,"[QRows] native moments %dx%d fold=%d\n",w,h,fold);return;}
    }
    // Independent x bands avoid recomputing row halos at thread boundaries.
    parallel_rows(3*nx,nt,[&](int lo,int hi){
        struct HRow {int y=-1,used=0;alignas(16) float v[5][B]{};};
        std::vector<HRow> ring(K);
        alignas(16) float pm[4][P],pz[4][P];
        for(int id=lo;id<hi;++id){
            int c=id%3,x0=(id/3)*B,nx0=std::min(B,w-x0),x1=x0+nx0;
            const auto& a=*ls[c];
            for(auto& rr:ring)rr.y=-1;
            const int low=std::max(0,4*x0-R),high=std::min(wq,4*(x1-1)+R+1);
            const int first=x0-3;
            auto get=[&](int yy)->HRow&{
                HRow& o=ring[yy%K];if(o.y==yy)return o;
                o.y=yy;o.used=0;
                auto beg=a.cells.begin()+ptrdiff_t(a.offsets[yy]),end=a.cells.begin()+ptrdiff_t(a.offsets[yy+1]);
                if(beg==end)return o;
                auto start=std::lower_bound(beg,end,unsigned(low),[](const auto& v,unsigned x){return v.x<x;});
                int phases=0;
                for(;start!=end&&int(start->x)<high;++start){
                    const auto& v=*start;int ph=int(v.x&3),ix=int(v.x>>2)-first;
                    if(!(phases&(1<<ph))){std::fill_n(pm[ph],P,0.f);std::fill_n(pz[ph],P,0.f);phases|=1<<ph;}
                    pm[ph][ix]=v.mass;pz[ph][ix]=v.signal;
                }
                if(!phases)return o;
                o.used=1;
                struct Tap {int k,phase,off;unsigned gap;};Tap taps[K];int n=0;unsigned gap=0;
                for(int j=0;j<K;++j){int d=j-R,ph=d&3;
                    if(phases&(1<<ph)){taps[n++]={j,ph,(d>>2)+3,gap};gap=0;}
                    else gap|=(t[j]>=0.f?3u:1u);
                }
                // Sparse in x only in the global interior; real boundary
                // pixels use all reflected taps and exactly the same recurrence.
                auto boundary=[&](int x){
                    float m[5]{};
                    for(int j=0;j<K;++j){int q=idx_reflect101(4*x+j-R,wq),ph=q&3,ix=(q>>2)-first;
                        float vm=0.f,vz=0.f;if(phases&(1<<ph)){vm=pm[ph][ix];vz=pz[ph][ix];}
                        m[0]=std::fma(g[j],vm,m[0]);m[1]=std::fma(t[j],vm,m[1]);m[2]=std::fma(u[j],vm,m[2]);
                        m[3]=std::fma(g[j],vz,m[3]);m[4]=std::fma(t[j],vz,m[4]);}
                    for(int q=0;q<5;++q)o.v[q][x-x0]=m[q];
                };
                int x=0;
                for(;x<nx0&&(x0+x)*4<R;++x)boundary(x+x0);
                for(;x+4<=nx0&&(x0+x+3)*4+R<wq;x+=4){
                    auto mg=z,mt=z,mu=z,zg=z,zt=z;
                    auto canon=[&](unsigned bits){if(bits&1){mg=vaddq_f32(mg,z);mu=vaddq_f32(mu,z);zg=vaddq_f32(zg,z);}
                        if(bits&2){mt=vaddq_f32(mt,z);zt=vaddq_f32(zt,z);}};
                    for(int a0=0;a0<n;++a0){const auto& q=taps[a0];int j=q.k;
                        if(q.gap)canon(q.gap);
                        auto m=vld1q_f32(pm[q.phase]+x+q.off),v=vld1q_f32(pz[q.phase]+x+q.off);
                        mg=vfmaq_n_f32(mg,m,g[j]);mt=vfmaq_n_f32(mt,m,t[j]);mu=vfmaq_n_f32(mu,m,u[j]);
                        zg=vfmaq_n_f32(zg,v,g[j]);zt=vfmaq_n_f32(zt,v,t[j]);}
                    if(gap)canon(gap);
                    vst1q_f32(o.v[0]+x,mg);vst1q_f32(o.v[1]+x,mt);vst1q_f32(o.v[2]+x,mu);
                    vst1q_f32(o.v[3]+x,zg);vst1q_f32(o.v[4]+x,zt);
                }
                for(;x<nx0;++x)boundary(x+x0);
                return o;
            };
            for(int y=0;y<h;++y){
                struct Tap {const HRow* row;int j;unsigned gap;};Tap taps[K];int n=0;unsigned gap=0;
                for(int j=0;j<K;++j){auto& o=get(idx_reflect101(4*y+j-R,hq));
                    if(o.used){taps[n++]={&o,j,gap};gap=0;}else gap|=t[j]>=0.f?3u:1u;
                }
                // The SIMD tail is lane-independent. Only real lanes are stored.
                for(int x=0;x<nx0;x+=4){
                    auto s=z,mx=z,my=z,vx=z,vy=z,xy=z,v=z,zx=z,zy=z;
                    auto canon=[&](unsigned b){if(b&1){s=vaddq_f32(s,z);mx=vaddq_f32(mx,z);vx=vaddq_f32(vx,z);
                        vy=vaddq_f32(vy,z);v=vaddq_f32(v,z);zx=vaddq_f32(zx,z);}
                        if(b&2){my=vaddq_f32(my,z);xy=vaddq_f32(xy,z);zy=vaddq_f32(zy,z);}};
                    for(int a0=0;a0<n;++a0){const auto& q=taps[a0];const int j=q.j;if(q.gap)canon(q.gap);
                        const auto& a1=q.row->v;
                        const auto mg=vld1q_f32(a1[0]+x),mt=vld1q_f32(a1[1]+x),mu=vld1q_f32(a1[2]+x);
                        const auto zg=vld1q_f32(a1[3]+x),zt=vld1q_f32(a1[4]+x);
                        s=vfmaq_n_f32(s,mg,g[j]);mx=vfmaq_n_f32(mx,mt,g[j]);my=vfmaq_n_f32(my,mg,t[j]);
                        vx=vfmaq_n_f32(vx,mu,g[j]);vy=vfmaq_n_f32(vy,mg,u[j]);xy=vfmaq_n_f32(xy,mt,t[j]);
                        v=vfmaq_n_f32(v,zg,g[j]);zx=vfmaq_n_f32(zx,zt,g[j]);zy=vfmaq_n_f32(zy,zg,t[j]);
                    }
                    if(gap)canon(gap);
                    const auto den=vmaxnmq_f32(s,vdupq_n_f32(1.e-8f)),mean=vdivq_f32(v,den);
                    mx=vdivq_f32(mx,den);my=vdivq_f32(my,den);
                    auto cx=vfmsq_f32(vdivq_f32(zx,den),mean,mx),cy=vfmsq_f32(vdivq_f32(zy,den),mean,my);
                    vx=vaddq_f32(vfmsq_f32(vdivq_f32(vx,den),mx,mx),vdupq_n_f32(reg));
                    vy=vaddq_f32(vfmsq_f32(vdivq_f32(vy,den),my,my),vdupq_n_f32(reg));
                    xy=vfmsq_f32(vdivq_f32(xy,den),mx,my);
                    auto det=vmaxnmq_f32(vdupq_n_f32(1.e-10f),vfmaq_f32(vnegq_f32(vmulq_f32(xy,xy)),vx,vy));
                    auto b0=vfmaq_f32(vnegq_f32(vmulq_f32(xy,cy)),vy,cx);
                    auto b1=vfmaq_f32(vnegq_f32(vmulq_f32(xy,cx)),vx,cy);
                    auto n1=vfmaq_f32(vmulq_f32(my,b1),mx,b0);
                    auto res=vbslq_f32(vcleq_f32(s,vdupq_n_f32(.025f)),mean,vsubq_f32(mean,vdivq_f32(n1,det)));
                    float o[4];vst1q_f32(o,res);
                    for(int l=0;l<std::min(4,nx0-x);++l)out[(size_t(y)*w+x0+x+l)*3+c]=o[l];
                }
            }
        }
    },1);
}
#endif

inline void lattice_1x_from_rowlists(
    const RawRbSubgridBank& bank, int fold, int H1, int W1, double sigma,
    std::vector<float>& out_hwc3, int n_threads
) {
    const int Hq = H1 * 4, Wq = W1 * 4;
    out_hwc3.assign(size_t(H1) * size_t(W1) * 3u, 0.0f);
    if (H1 <= 0 || W1 <= 0) return;

    const int rad = std::max(1, int(std::ceil(3.5 * sigma * 4.0)));
    const int klen = 2 * rad + 1;
    std::vector<float> kg(static_cast<size_t>(klen)), kt(static_cast<size_t>(klen)), ku(static_cast<size_t>(klen));
    for (int i = -rad; i <= rad; ++i) {
        const double pos = 0.25 * double(i);
        const double g = std::exp(-0.5 * (pos / sigma) * (pos / sigma));
        kg[size_t(i + rad)] = float(g);
        kt[size_t(i + rad)] = float(g * pos);
        ku[size_t(i + rad)] = float(g * pos * pos);
    }

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(HQ_FROZEN_M1_ARITHMETIC)
    if (rad == 11 && W1 >= 16) {
        mf_lattice_rows(bank,fold,H1,W1,kg,kt,ku,float(.035*sigma*sigma),out_hwc3.data(),n_threads);
        return;
    }
#endif
    // Horizontal pass ONLY on 4x-strided columns xq = 4*x (1x native centres), storing [s, v, mx, cx, vx] per channel -> 6 scalars: s, mx, vx per ch & v, cx per ch -> 6*3 = 18? Simpler: 3 moments (g, t, u) of (m, z) -> 5 values per channel [mg, mt, mu, zg, zt] = 15 floats!
    constexpr int F = 15;
    const float reg_v = float(0.035 * sigma * sigma);
    const int slots=std::min(Hq,klen);
    parallel_rows(H1,n_threads,[&](int y0,int y1){
        std::vector<float> hbuf(size_t(slots)*W1*F), m(size_t(Wq)*3), z(m.size());
        std::vector<int> seen(slots,-1);
        auto fetch=[&](int yy) {
            const int slot=yy%slots;
            if(seen[slot]==yy)return;
            seen[slot]=yy;std::fill(m.begin(),m.end(),0.f);std::fill(z.begin(),z.end(),0.f);
            for(int c=0;c<3;++c){
                const auto& rr=c==1?bank.green_rows[fold]:bank.rb_rows[fold][c/2];
                for(size_t n=rr.offsets[yy];n<rr.offsets[size_t(yy)+1];++n) {
                    const auto& s=rr.cells[n];size_t p=size_t(s.x)*3+c;m[p]=s.mass;z[p]=s.signal;
                }
            }
            const float* __restrict mrow=m.data();const float* __restrict zrow=z.data();
            float* __restrict drow=hbuf.data()+size_t(slot)*W1*F;
            for (int x = 0; x < W1; ++x) {
                const int xq = x * 4;
                float acc[F]{};
                for (int k = -rad; k <= rad; ++k) {
                    const int xx = idx_reflect101(xq + k, Wq);
                    const float wg = kg[size_t(k + rad)];
                    const float wt = kt[size_t(k + rad)];
                    const float wu = ku[size_t(k + rad)];
                    const float* mp = mrow + size_t(xx) * 3u;
                    const float* zp = zrow + size_t(xx) * 3u;
                    for (int c = 0; c < 3; ++c) {
                        const float m = mp[c], z = zp[c];
                        acc[c * 5 + 0] += wg * m;
                        acc[c * 5 + 1] += wt * m;
                        acc[c * 5 + 2] += wu * m;
                        acc[c * 5 + 3] += wg * z;
                        acc[c * 5 + 4] += wt * z;
                    }
                }
                std::memcpy(drow + size_t(x) * size_t(F), acc, sizeof(acc));
            }
        };
        for (int y = y0; y < y1; ++y) {
            const int yq = y * 4;
            float* __restrict out_row = out_hwc3.data() + size_t(y) * size_t(W1) * 3u;
            for(int k=-rad;k<=rad;++k)fetch(idx_reflect101(yq+k,Hq));
            for (int x = 0; x < W1; ++x) {
                float s_c[3]{}, mx_c[3]{}, my_c[3]{}, vx_c[3]{}, vy_c[3]{}, xy_c[3]{};
                float v_c[3]{}, zx_c[3]{}, zy_c[3]{};
                for (int k = -rad; k <= rad; ++k) {
                    const int yy = idx_reflect101(yq + k, Hq)%slots;
                    const float wg = kg[size_t(k + rad)];
                    const float wt = kt[size_t(k + rad)];
                    const float wu = ku[size_t(k + rad)];
                    const float* hp = hbuf.data() + (size_t(yy) * size_t(W1) + size_t(x)) * size_t(F);
                    for (int c = 0; c < 3; ++c) {
                        const float mg = hp[c * 5 + 0], mt = hp[c * 5 + 1], mu = hp[c * 5 + 2];
                        const float zg = hp[c * 5 + 3], zt = hp[c * 5 + 4];
                        s_c[c]  += wg * mg;
                        mx_c[c] += wg * mt;
                        my_c[c] += wt * mg;
                        vx_c[c] += wg * mu;
                        vy_c[c] += wu * mg;
                        xy_c[c] += wt * mt;
                        v_c[c]  += wg * zg;
                        zx_c[c] += wg * zt;
                        zy_c[c] += wt * zg;
                    }
                }
                for (int c = 0; c < 3; ++c) {
                    const float den = std::max(1e-8f, s_c[c]);
                    const float mean = v_c[c] / den;
                    if (s_c[c] <= 0.025f) {
                        out_row[x * 3 + c] = mean;
                        continue;
                    }
                    const float mx = mx_c[c] / den;
                    const float my = my_c[c] / den;
                    const float cx = zx_c[c] / den - mean * mx;
                    const float cy = zy_c[c] / den - mean * my;
                    const float vx = vx_c[c] / den - mx * mx + reg_v;
                    const float vy = vy_c[c] / den - my * my + reg_v;
                    const float xy = xy_c[c] / den - mx * my;
                    const float det = std::max(1e-10f, vx * vy - xy * xy);
                    out_row[x * 3 + c] = mean - (mx * (vy * cx - xy * cy) + my * (vx * cy - xy * cx)) / det;
                }
            }
        }
    });
}

} // namespace detail

// Public access to precision_field::poly(z, r) for HWC3 or single-channel verification
inline void poly_surface_hwc3(
    const float* src_hwc3, float* dst_hwc3, int H, int W, double r, int n_threads = 1
) {
    std::vector<float> tg, td;
    detail::poly_reflect<3>(src_hwc3, dst_hwc3, H, W, r, tg, td, n_threads);
}

inline void poly_surface_hw1(
    const float* src_hw, float* dst_hw, int H, int W, double r, int n_threads = 1
) {
    std::vector<float> tg, td;
    detail::poly_reflect<1>(src_hw, dst_hw, H, W, r, tg, td, n_threads);
}

// 2-half entry point directly given (a, b). If mass_a_hw != nullptr, fold_a_hwc3 is normalized by max(1e-8, mass_a_hw).
inline ManifoldStats projected_background_twofold(
    float* master_hwc3, int Ho, int Wo, int scale,
    const float* fold_a_hwc3, const float* mass_a_hw,
    const float* fold_b_hwc3, const float* mass_b_hw,
    int H1, int W1, int n_threads = 1, const float* original=nullptr
) {
    ManifoldStats stats{};
    stats.scale = scale;
    if (!master_hwc3 || !fold_a_hwc3 || !fold_b_hwc3) return stats;
    if ((scale != 1 && scale != 2) || H1 < 8 || W1 < 8 || Ho != H1 * scale || Wo != W1 * scale) return stats;

    const size_t n1 = size_t(H1) * size_t(W1);
    const size_t n1_3 = n1 * 3u;
    const size_t no = size_t(Ho) * size_t(Wo);
    const size_t no_3 = no * 3u;

    std::vector<float> snapshot;if(!original)snapshot.assign(master_hwc3,master_hwc3+no_3);
    const float* master_orig=original?original:snapshot.data();
    std::vector<float> storage_a,storage_b;
    const float* a=fold_a_hwc3;const float* b=fold_b_hwc3;
    if(mass_a_hw || mass_b_hw){
    storage_a.resize(n1_3);storage_b.resize(n1_3);
    detail::parallel_rows(H1, n_threads, [&](int y0, int y1) {
        for (size_t p = size_t(y0) * size_t(W1); p < size_t(y1) * size_t(W1); ++p) {
            const float inv_a = mass_a_hw ? (1.0f / std::max(1e-8f, mass_a_hw[p])) : 1.0f;
            const float inv_b = mass_b_hw ? (1.0f / std::max(1e-8f, mass_b_hw[p])) : 1.0f;
            for (int c = 0; c < 3; ++c) {
                storage_a[p * 3u + c] = fold_a_hwc3[p * 3u + c] * inv_a;
                storage_b[p * 3u + c] = fold_b_hwc3[p * 3u + c] * inv_b;
            }
        }
    });

    a=storage_a.data();b=storage_b.data();
    }
    const int Hs = (H1 + 2) / 3;
    const int Ws = (W1 + 2) / 3;
    const int my = (H1 > 28) ? 12 : 0;
    const int mx = (W1 > 28) ? 12 : 0;

    std::vector<float> proj6_sub, purity_sub;
    std::vector<float> pa(n1_3),pb(n1_3),da(n1_3),db(n1_3);
    auto& diff2=da;auto& prod=db;auto& noise=pa;auto& signal=pb;auto& gain_1x=da;
    std::vector<float> du(no_3),orth(no_3);auto& poly_x=du;auto& raw=orth;auto& poly_raw=orth;
    std::vector<float> scratch1, scratch2, ker;

    for (size_t si = 0; si < detail::kManifoldRadii.size(); ++si) {
        const double r = detail::kManifoldRadii[si];
        detail::compute_cross_colour_tensor(
            a, b, H1, W1, r, proj6_sub, purity_sub, scratch1, scratch2, n_threads);

        detail::poly_reflect<3>(a, pa.data(), H1, W1, r, scratch1, scratch2, n_threads);
        detail::poly_reflect<3>(b, pb.data(), H1, W1, r, scratch1, scratch2, n_threads);
        detail::poly_reflect<3>(
            master_hwc3, poly_x.data(), Ho, Wo, r * double(scale), scratch1, scratch2, n_threads);
        detail::mf_folds_projection(a,b,pa.data(),pb.data(),master_hwc3,poly_x.data(),orth.data(),
            diff2.data(),prod.data(),proj6_sub.data(),purity_sub.data(),Hs,Ws,H1,W1,scale,n_threads);
        if(scale!=1) {
            detail::parallel_rows(Ho,n_threads,[&](int lo,int hi){for(size_t i=size_t(lo)*Wo*3;i<size_t(hi)*Wo*3;++i)du[i]=master_hwc3[i]-poly_x[i];});
            detail::subtract_tangent_projection(du.data(),orth.data(),Ho,Wo,scale,proj6_sub.data(),purity_sub.data(),Hs,Ws,n_threads);
        }

        float med_diff2[3]{};
        if(!(scale==1 && detail::pk_rank3(H1,W1,my,mx,n_threads,diff2.data(),nullptr,nullptr,med_diff2)))
        detail::median3(H1,W1,my,mx,n_threads,[&](int p,int c,float& v){v=diff2[size_t(p)*3+c];return true;},-1.f,med_diff2);
        for(int c=0;c<3;++c)med_diff2[c]/=detail::kChi2Med;
        detail::gauss_reflect<3>(diff2.data(), noise.data(), H1, W1, std::max(3.0, r), scratch1, ker, n_threads);
        detail::parallel_rows(H1,n_threads,[&](int lo,int hi){for(size_t p=size_t(lo)*W1;p<size_t(hi)*W1;++p) {
            for (int c = 0; c < 3; ++c) {
                noise[p * 3u + c] = 0.8f * noise[p * 3u + c] + 0.2f * med_diff2[c] + 1e-12f;
            }
        }});

        detail::gauss_reflect<3>(prod.data(), signal.data(), H1, W1, std::max(1.0, 0.55 * r), scratch1, ker, n_threads);
        detail::parallel_rows(H1,n_threads,[&](int l,int u){for(size_t i=size_t(l)*W1*3;i<size_t(u)*W1*3;++i)signal[i]=std::max(0.0f,signal[i]);});

        std::array<float, 3> rat{0.12f, 0.12f, 0.12f};
        float elig[3];
        if(!(scale==1 && detail::pk_rank3(H1,W1,my,mx,n_threads,orth.data(),noise.data(),signal.data(),elig)))
        detail::median3(H1,W1,my,mx,n_threads,[&](int p,int c,float& v){
            size_t i=size_t(p)*3+c;float nv=noise[i];
            if(!(signal[i]/nv<.40f))return false;
            const int y=p/W1,x=p-y*W1;const float ob=orth[(size_t(y*scale)*Wo+x*scale)*3+c];v=ob*ob/nv;return true;
        },-2.f,elig);
        // A below-65-sample default is the unmodified, unclamped 0.12. Use a
        // distinct sentinel: 0.0 is itself a valid physical median.
        for(int c=0;c<3;++c)rat[c]=detail::clamp_v(elig[c]>=0.f?elig[c]/detail::kChi2Med:.12f,.035f,.90f);
        detail::parallel_rows(H1,n_threads,[&](int lo,int hi){for(size_t p=size_t(lo)*W1;p<size_t(hi)*W1;++p) {
            for (int c = 0; c < 3; ++c) {
                const float rn = rat[size_t(c)] * noise[p * 3u + c];
                gain_1x[p * 3u + c] = rn / (rn + signal[p * 3u + c] + 1e-12f);
            }
        }});

        double gain_sum[3]{};
        if (scale == 1) {
            for (size_t p = 0; p < no; ++p) {
                for (int c = 0; c < 3; ++c) {
                    const float g = gain_1x[p * 3u + c];
                    gain_sum[c] += double(g);
                    raw[p * 3u + c] = g * orth[p * 3u + c];
                }
            }
        } else {
            const float inv_sc = 1.0f / float(scale);
            detail::parallel_rows(Ho, n_threads, [&](int y0, int y1) {
                for (int y = y0; y < y1; ++y) {
                    const float sy = float(y) * inv_sc;
                    for (int x = 0; x < Wo; ++x) {
                        const float sx = float(x) * inv_sc;
                        float g3[3];
                        detail::bilerp_replicate_pixel<3>(gain_1x.data(), H1, W1, sy, sx, g3);
                        const size_t io = (size_t(y) * size_t(Wo) + size_t(x)) * 3u;
                        raw[io + 0] = g3[0] * orth[io + 0];
                        raw[io + 1] = g3[1] * orth[io + 1];
                        raw[io + 2] = g3[2] * orth[io + 2];
                    }
                }
            });
            for (size_t p = 0; p < n1; ++p) {
                for (int c = 0; c < 3; ++c) gain_sum[c] += double(gain_1x[p * 3u + c]);
            }
        }

        // Re-project in-place via temporary du buffer and subtract DC-conserving high-pass update
        detail::subtract_tangent_projection(
            raw.data(), du.data(), Ho, Wo, scale, proj6_sub.data(), purity_sub.data(), Hs, Ws, n_threads);
        detail::poly_reflect<3>(
            du.data(), poly_raw.data(), Ho, Wo, r * double(scale), scratch1, scratch2, n_threads);

        detail::parallel_rows(Ho,n_threads,[&](int l,int u){for(size_t i=size_t(l)*Wo*3;i<size_t(u)*Wo*3;++i)master_hwc3[i]-=du[i]-poly_raw[i];});

        double pur_sum = 0.0;
        for (float pv : purity_sub) pur_sum += double(pv);

        ManifoldScaleInfo& info = stats.scales[si];
        info.radius = float(r);
        info.ratio = rat;
        info.mean_purity = purity_sub.empty() ? 0.0f : float(pur_sum / double(purity_sub.size()));
        const double g_den = double(n1);
        info.mean_gain = {
            float(gain_sum[0] / g_den),
            float(gain_sum[1] / g_den),
            float(gain_sum[2] / g_den),
        };
    }

    double sq_d[3]{}, sum_d[3]{};
    for (size_t p = 0; p < no; ++p) {
        for (int c = 0; c < 3; ++c) {
            const double d = double(master_hwc3[p * 3u + c]) - double(master_orig[p * 3u + c]);
            sq_d[c] += d * d;
            sum_d[c] += d;
        }
    }
    for (int c = 0; c < 3; ++c) {
        stats.rms_removed[size_t(c)] = std::sqrt(sq_d[c] / double(no));
        stats.mean_drift[size_t(c)] = sum_d[c] / double(no);
    }
    stats.applied = true;
    return stats;
}

// 4-fold entry point when >= 8 exposures are grouped into k % 4 (precision_field.py:projected_background)
inline ManifoldStats projected_background(
    float* master_hwc3, int Ho, int Wo, int scale,
    const float* folds_4_hwc3, const float* mass_4_hw,
    int H1, int W1, int n_threads = 1
) {
    ManifoldStats stats{};
    stats.scale = scale;
    if (!master_hwc3 || !folds_4_hwc3 || H1 < 8 || W1 < 8) return stats;

    const size_t n1 = size_t(H1) * size_t(W1);
    const size_t n1_3 = n1 * 3u;
    std::vector<float> sum_a(n1_3), sum_b(n1_3), mass_a(n1), mass_b(n1);

    const float* f0 = folds_4_hwc3 + 0u * n1_3;
    const float* f1 = folds_4_hwc3 + 1u * n1_3;
    const float* f2 = folds_4_hwc3 + 2u * n1_3;
    const float* f3 = folds_4_hwc3 + 3u * n1_3;

    detail::parallel_rows(H1, n_threads, [&](int y0, int y1) {
        for (size_t p = size_t(y0) * size_t(W1); p < size_t(y1) * size_t(W1); ++p) {
            for (int c = 0; c < 3; ++c) {
                sum_a[p * 3u + c] = f0[p * 3u + c] + f3[p * 3u + c];
                sum_b[p * 3u + c] = f1[p * 3u + c] + f2[p * 3u + c];
            }
            if (mass_4_hw) {
                mass_a[p] = mass_4_hw[0u * n1 + p] + mass_4_hw[3u * n1 + p];
                mass_b[p] = mass_4_hw[1u * n1 + p] + mass_4_hw[2u * n1 + p];
            } else {
                mass_a[p] = 2.0f;
                mass_b[p] = 2.0f;
            }
        }
    });

    return projected_background_twofold(
        master_hwc3, Ho, Wo, scale,
        sum_a.data(), mass_a.data(), sum_b.data(), mass_b.data(),
        H1, W1, n_threads);
}

// Build RawRbSubgridBank from rigid shifts (rx = c + shifts_dx[f], ry = r + shifts_dy[f])
inline RawRbSubgridBank build_raw_rb_subgrid_bank_rigid(
    int n_frames, const float* const* raw_frames,
    int H1, int W1, int band_origin_y,
    const uint8_t (&cfa6x6)[6][6],
    const float* shifts_dx, const float* shifts_dy,
    const float* frame_weights = nullptr,
    const float* sat_levels = nullptr,
    float default_sat = 0.985f,
    bool skip_frame0_anchor = true
) {
    RawRbSubgridBank bank{};
    if (n_frames <= 0 || !raw_frames || H1 <= 0 || W1 <= 0) return bank;

    bank.H1 = H1;
    bank.W1 = W1;
    bank.Hq = H1 * RawRbSubgridBank::kQ;
    bank.Wq = W1 * RawRbSubgridBank::kQ;
    bank.nt_y = (H1 + RawRbSubgridBank::kTile - 1) / RawRbSubgridBank::kTile;
    bank.nt_x = (W1 + RawRbSubgridBank::kTile - 1) / RawRbSubgridBank::kTile;
    const size_t n_tiles = size_t(bank.nt_y) * size_t(bank.nt_x);
    const size_t nq3 = size_t(bank.Hq) * size_t(bank.Wq) * 3u;

    for (int h = 0; h < 2; ++h) {
        bank.signal[size_t(h)].assign(nq3, 0.0f);
        bank.mass[size_t(h)].assign(nq3, 0.0f);
        for (int rb = 0; rb < 2; ++rb) {
            bank.tile_offsets[size_t(h)][size_t(rb)].assign(n_tiles + 1u, 0u);
        }
    }

    std::array<std::array<std::vector<uint32_t>, 2>, 2> counts;
    for (int h = 0; h < 2; ++h)
        for (int rb = 0; rb < 2; ++rb)
            counts[size_t(h)][size_t(rb)].assign(n_tiles, 0u);

    const int by6 = ((band_origin_y % 6) + 6) % 6;
    std::array<std::vector<float>, 2> cov_half = {
        std::vector<float>(size_t(H1) * size_t(W1), 0.0f),
        std::vector<float>(size_t(H1) * size_t(W1), 0.0f),
    };

    // Pass 1: Splat Q=4 subgrid and count per-16x16-tile R/B samples
    int comp_ord = 0;
    for (int f = 0; f < n_frames; ++f) {
        if (f == 0 && skip_frame0_anchor) continue;
        const float* rptr = raw_frames[f];
        if (!rptr) continue;
        const int half = comp_ord % 2;
        ++comp_ord;
        ++bank.fold_frame_counts[size_t(half)];

        const float dx = shifts_dx ? shifts_dx[f] : 0.0f;
        const float dy = shifts_dy ? shifts_dy[f] : 0.0f;
        const float fw = frame_weights ? frame_weights[f] : 1.0f;
        const float sat = sat_levels ? sat_levels[f] : default_sat;
        if (!(fw > 0.0f) || !std::isfinite(dx + dy)) continue;

        float* __restrict mf = bank.mass[size_t(half)].data();
        float* __restrict zf = bank.signal[size_t(half)].data();
        float* __restrict cf = cov_half[size_t(half)].data();

        for (int r = 0; r < H1; ++r) {
            const float ry = float(r) + dy;
            const int yy_q = int(std::rint(float(RawRbSubgridBank::kQ) * ry));
            if (unsigned(yy_q) >= unsigned(bank.Hq)) continue;
            const int iy1 = detail::clamp_v(int(std::rint(ry)), 0, H1 - 1);
            const int ty = detail::clamp_v(int(ry) / RawRbSubgridBank::kTile, 0, bank.nt_y - 1);
            const uint8_t* rcfa = cfa6x6[(r + by6) % 6];
            const float* __restrict rrow = rptr + size_t(r) * size_t(W1);

            for (int c = 0; c < W1; ++c) {
                const float v = rrow[c];
                if (!std::isfinite(v) || v <= -0.08f || v >= sat) continue;
                const float rx = float(c) + dx;
                const int xx_q = int(std::rint(float(RawRbSubgridBank::kQ) * rx));
                if (unsigned(xx_q) >= unsigned(bank.Wq)) continue;

                const uint8_t ch = rcfa[c % 6];
                if (ch > 2u) continue;

                const size_t qidx = (size_t(yy_q) * size_t(bank.Wq) + size_t(xx_q)) * 3u + size_t(ch);
                mf[qidx] += fw;
                zf[qidx] += fw * v;
                const int ix1 = detail::clamp_v(int(std::rint(rx)), 0, W1 - 1);
                cf[size_t(iy1) * size_t(W1) + size_t(ix1)] += fw;

                if (ch == 0u || ch == 2u) {
                    const int rb = (ch == 0u) ? 0 : 1;
                    const int tx = detail::clamp_v(int(rx) / RawRbSubgridBank::kTile, 0, bank.nt_x - 1);
                    ++counts[size_t(half)][size_t(rb)][size_t(ty) * size_t(bank.nt_x) + size_t(tx)];
                }
            }
        }
    }

    // Build CSR offsets and allocate compact sample vectors
    std::array<std::array<std::vector<uint32_t>, 2>, 2> cursor;
    for (int h = 0; h < 2; ++h) {
        for (int rb = 0; rb < 2; ++rb) {
            auto& off = bank.tile_offsets[size_t(h)][size_t(rb)];
            uint32_t sum = 0u;
            for (size_t t = 0; t < n_tiles; ++t) {
                off[t] = sum;
                sum += counts[size_t(h)][size_t(rb)][t];
            }
            off[n_tiles] = sum;
            bank.samples[size_t(h)][size_t(rb)].resize(size_t(sum));
            cursor[size_t(h)][size_t(rb)] = off;
        }
    }

    // Pass 2: Populate CSR R/B sample lists
    comp_ord = 0;
    for (int f = 0; f < n_frames; ++f) {
        if (f == 0 && skip_frame0_anchor) continue;
        const float* rptr = raw_frames[f];
        if (!rptr) continue;
        const int half = comp_ord % 2;
        ++comp_ord;

        const float dx = shifts_dx ? shifts_dx[f] : 0.0f;
        const float dy = shifts_dy ? shifts_dy[f] : 0.0f;
        const float fw = frame_weights ? frame_weights[f] : 1.0f;
        const float sat = sat_levels ? sat_levels[f] : default_sat;
        if (!(fw > 0.0f) || !std::isfinite(dx + dy)) continue;

        for (int r = 0; r < H1; ++r) {
            const float ry = float(r) + dy;
            const int yy_q = int(std::rint(float(RawRbSubgridBank::kQ) * ry));
            if (unsigned(yy_q) >= unsigned(bank.Hq)) continue;
            const int ty = detail::clamp_v(int(ry) / RawRbSubgridBank::kTile, 0, bank.nt_y - 1);
            const uint8_t* rcfa = cfa6x6[(r + by6) % 6];
            const float* __restrict rrow = rptr + size_t(r) * size_t(W1);

            for (int c = 0; c < W1; ++c) {
                const uint8_t ch = rcfa[c % 6];
                if (ch != 0u && ch != 2u) continue;
                const float v = rrow[c];
                if (!std::isfinite(v) || v <= -0.08f || v >= sat) continue;
                const float rx = float(c) + dx;
                const int xx_q = int(std::rint(float(RawRbSubgridBank::kQ) * rx));
                if (unsigned(xx_q) >= unsigned(bank.Wq)) continue;

                const int rb = (ch == 0u) ? 0 : 1;
                const int tx = detail::clamp_v(int(rx) / RawRbSubgridBank::kTile, 0, bank.nt_x - 1);
                const size_t tid = size_t(ty) * size_t(bank.nt_x) + size_t(tx);
                const uint32_t pos = cursor[size_t(half)][size_t(rb)][tid]++;
                bank.samples[size_t(half)][size_t(rb)][pos] = RawRbSample{rx, ry, v, fw};
            }
        }
    }

    bank.min_cov_1x.resize(size_t(H1) * size_t(W1));
    for (size_t i = 0; i < bank.min_cov_1x.size(); ++i) {
        bank.min_cov_1x[i] = std::min(cov_half[0][i], cov_half[1][i]);
    }
    return bank;
}

// Build RawRbSubgridBank from optical flows (band_fy, band_fx, band_mw) for nj_1x_debayer.hpp / heraw_sr2x.cpp
inline RawRbSubgridBank build_raw_rb_subgrid_bank(
    int sub_H1, int W1, int band_origin_y,
    const uint8_t (&cfa6x6)[6][6],
    const std::vector<std::vector<float>>& raw_frames,
    const std::vector<std::vector<float>>& flows_fy,
    const std::vector<std::vector<float>>& flows_fx,
    const std::vector<std::vector<float>>& mw_half,
    const std::vector<int>* use_indices = nullptr,
    const std::vector<uint8_t>* dup_exposure = nullptr,
    const std::vector<std::vector<uint8_t>>* raw_censored = nullptr,
    const float* sat_levels = nullptr,
    float default_sat = 0.985f,
    const std::vector<float>* frame_rel_weights = nullptr,
    const float lca_coeffs[4] = nullptr,
    const std::vector<float>* frame_ois_shifts = nullptr,
    float opt_cy_1x = 0.0f, float opt_cx_1x = 0.0f, float inv_opt_r_1x = 0.0f,
    float grid_offset_1x = 0.0f,
    int win_y0 = 0, int win_h = -1, int win_x0 = 0, int win_w = -1,
    bool skip_frame0_anchor = true, int gather_threads = 1, bool build_slab = false
) {
    RawRbSubgridBank bank{};
    if (sub_H1 <= 0 || W1 <= 0 || raw_frames.empty()) return bank;

    const int wy0 = detail::clamp_v(win_y0, 0, sub_H1);
    const int wx0 = detail::clamp_v(win_x0, 0, W1);
    const int th = (win_h < 0) ? (sub_H1 - wy0) : detail::clamp_v(win_h, 0, sub_H1 - wy0);
    const int tw = (win_w < 0) ? (W1 - wx0) : detail::clamp_v(win_w, 0, W1 - wx0);
    if (th <= 0 || tw <= 0) return bank;

    const int sub_Hh = sub_H1 / 2;
    const int Wh = W1 / 2;
    const size_t n1_band = size_t(sub_H1) * size_t(W1);
    const size_t nh_band = size_t(sub_Hh) * size_t(Wh);

    struct ActiveComp {
        int idx = 0;
        int half = 0;
        float sat = 0.985f;
        float rel_w = 1.0f;
        bool const_flow = true;
        float min_dy = 0.0f, max_dy = 0.0f;
        float min_dx = 0.0f, max_dx = 0.0f;
        bool unit_mw = true;
        float ois[4]{};
    };

    std::vector<int> frame_list;
    if (use_indices) {
        frame_list = *use_indices;
    } else {
        frame_list.resize(raw_frames.size());
        for (size_t j = 0; j < raw_frames.size(); ++j) frame_list[j] = int(j);
    }

    std::vector<ActiveComp> active;
    active.reserve(frame_list.size());
    int comp_ord = 0;
    for (int fidx : frame_list) {
        if (fidx < 0 || size_t(fidx) >= raw_frames.size()) continue;
        if (fidx == 0 && skip_frame0_anchor) continue;
        if (fidx > 0 && dup_exposure && size_t(fidx) < dup_exposure->size() && (*dup_exposure)[size_t(fidx)]) continue;
        if (raw_frames[size_t(fidx)].size() != n1_band) continue;

        ActiveComp ac{};
        ac.idx = fidx;
        ac.half = comp_ord % 2;
        ++comp_ord;
        ac.sat = sat_levels ? sat_levels[fidx] : default_sat;
        ac.rel_w = (frame_rel_weights && size_t(fidx) < frame_rel_weights->size())
            ? (*frame_rel_weights)[size_t(fidx)]
            : 1.0f;
        if (frame_ois_shifts && frame_ois_shifts->size() >= size_t(fidx + 1) * 4u) {
            for (int k = 0; k < 4; ++k) ac.ois[k] = (*frame_ois_shifts)[size_t(fidx) * 4u + size_t(k)];
        }
        if (fidx > 0 && size_t(fidx) < flows_fy.size() && size_t(fidx) < flows_fx.size() &&
            flows_fy[size_t(fidx)].size() == nh_band && flows_fx[size_t(fidx)].size() == nh_band && nh_band > 0u) {
            const float fy0 = 2.0f * flows_fy[size_t(fidx)][0];
            const float fx0 = 2.0f * flows_fx[size_t(fidx)][0];
            ac.min_dy = ac.max_dy = fy0;
            ac.min_dx = ac.max_dx = fx0;
            for (size_t i = 1; i < nh_band; ++i) {
                const float dy = 2.0f * flows_fy[size_t(fidx)][i];
                const float dx = 2.0f * flows_fx[size_t(fidx)][i];
                if (!std::isfinite(dy + dx)) continue;
                ac.min_dy = std::min(ac.min_dy, dy);
                ac.max_dy = std::max(ac.max_dy, dy);
                ac.min_dx = std::min(ac.min_dx, dx);
                ac.max_dx = std::max(ac.max_dx, dx);
            }
            ac.const_flow = (std::fabs(ac.max_dy - ac.min_dy) < 1e-6f &&
                             std::fabs(ac.max_dx - ac.min_dx) < 1e-6f);
        }
        if (fidx > 0 && size_t(fidx) < mw_half.size() && mw_half[size_t(fidx)].size() == nh_band) {
            for (float v : mw_half[size_t(fidx)]) {
                if (!(v >= 0.9999f)) { ac.unit_mw = false; break; }
            }
        }
        if (ac.rel_w > 0.0f) {
            ++bank.fold_frame_counts[size_t(ac.half)];
            active.push_back(ac);
        }
    }

    if (bank.fold_frame_counts[0] < 1 || bank.fold_frame_counts[1] < 1) return RawRbSubgridBank{};

    bank.H1 = th;
    bank.W1 = tw;
    bank.Hq = th * RawRbSubgridBank::kQ;
    bank.Wq = tw * RawRbSubgridBank::kQ;
    bank.nt_y = (th + RawRbSubgridBank::kTile - 1) / RawRbSubgridBank::kTile;
    bank.nt_x = (tw + RawRbSubgridBank::kTile - 1) / RawRbSubgridBank::kTile;
    const size_t n_tiles = size_t(bank.nt_y) * size_t(bank.nt_x);
    const size_t nq3 = size_t(bank.Hq) * size_t(bank.Wq) * 3u;
    struct Deposit { uint32_t local; float w, v; };
    // Stable within each slab: one worker owns one fold, and native source
    // order within that fold is untouched. The float multiplication remains
    // inside the original fused update, never stored as a rounded product.
    constexpr int QROWS=24;
    const int ns=(bank.Hq+QROWS-1)/QROWS;
    std::array<std::vector<std::vector<Deposit>>,2> deposits;
    if(build_slab)for(auto& v:deposits)v.resize(ns);


    for (int h = 0; h < 2; ++h) {
        if(!build_slab){
        bank.signal[size_t(h)].assign(nq3, 0.0f);
        bank.mass[size_t(h)].assign(nq3, 0.0f);
        }
        for (int rb = 0; rb < 2; ++rb) {
            bank.tile_offsets[size_t(h)][size_t(rb)].assign(n_tiles + 1u, 0u);
        }
    }

    const float lca0 = lca_coeffs ? lca_coeffs[0] : 0.0f;
    const float lca1 = lca_coeffs ? lca_coeffs[1] : 0.0f;
    const float lca2 = lca_coeffs ? lca_coeffs[2] : 0.0f;
    const float lca3 = lca_coeffs ? lca_coeffs[3] : 0.0f;
    const bool has_lca = (std::fabs(lca0) + std::fabs(lca1) + std::fabs(lca2) + std::fabs(lca3)) > 1e-8f;
    const float opt_r_max_1x = (inv_opt_r_1x > 1e-8f)
        ? (1.0f / inv_opt_r_1x)
        : (0.5f * float(std::max(sub_H1, W1)));
    const float max_lca_px = has_lca
        ? (opt_r_max_1x *
           std::max(std::fabs(lca0) + 2.0f * std::fabs(lca1), std::fabs(lca2) + 2.0f * std::fabs(lca3)))
        : 0.0f;

    auto bilerp_half = [&](const float* p, float hy, float hx) noexcept -> float {
        if (sub_Hh <= 0 || Wh <= 0) return 1.0f;
        float out1[1];
        detail::bilerp_replicate_pixel<1>(p, sub_Hh, Wh, hy, hx, out1);
        return out1[0];
    };

    auto invert_flow_px = [&](int fidx, float sr, float sc_x, float& yb, float& xb) noexcept {
        yb = sr; xb = sc_x;
        if (fidx <= 0 || sub_Hh <= 0 || Wh <= 0) return;
        const float* py = flows_fy[size_t(fidx)].data();
        const float* px = flows_fx[size_t(fidx)].data();
        for (int k = 0; k < 5; ++k) {
            float dy1[1], dx1[1];
            detail::bilerp_replicate_pixel<1>(py, sub_Hh, Wh, 0.5f * yb, 0.5f * xb, dy1);
            detail::bilerp_replicate_pixel<1>(px, sub_Hh, Wh, 0.5f * yb, 0.5f * xb, dx1);
            const float yn = sr - 2.0f * dy1[0], xn = sc_x - 2.0f * dx1[0];
            if (std::bit_cast<uint32_t>(yn)==std::bit_cast<uint32_t>(yb) &&
                std::bit_cast<uint32_t>(xn)==std::bit_cast<uint32_t>(xb)) break;
            yb = yn; xb = xn;
        }
    };

    if(build_slab){
        // Each source pixel belongs to a primary worker; that worker certifies
        // that every destination owner sees this source row. If an arbitrary
        // registration exceeds the small halo, retry the frozen all-site path.
        constexpr int grain=32,halo=2,B=RawRbSubgridBank::kTile;
        const int groups=(th+grain-1)/grain;
        using Cell=RawRbSubgridBank::RawCell;
        struct Part {std::array<RawRbSubgridBank::RowList,3> rows;
                     std::vector<std::array<std::vector<RawRbSample>,2>> tiles;};
        std::vector<Part> parts(size_t(2)*groups);
        std::array<std::vector<float>,2> cov;
        for(auto& cc:cov)cc.resize(size_t(th)*tw);
        const int by6=((band_origin_y%6)+6)%6;
        std::atomic<bool> good{true};
        detail::parallel_rows(2*groups,gather_threads,[&](int lo,int hi){
            struct MZ{float m=0.f,z=0.f;};
            for(int id=lo;id<hi;++id){
                if(!good.load(std::memory_order_relaxed))break;
                const int f=id/groups,g=id%groups,first=g*grain,last=std::min(first+grain,th);
                const int nr=last-first;auto& dst=parts[id];
                dst.tiles.resize(size_t((nr+B-1)/B)*bank.nt_x);
                // Allocate a small plane only when an actual post-flow landing
                // occupies this quarter phase. All phases have the same exact
                // native coordinates as their corresponding dense Q4 cells.
                std::array<std::vector<MZ>,48> planes;
                std::array<unsigned,12> active_x{};
                for(const auto& ac:active){
                    if(ac.half!=f)continue;
        const float max_ois = std::max({
            std::fabs(ac.ois[0]), std::fabs(ac.ois[1]),
            std::fabs(ac.ois[2]), std::fabs(ac.ois[3])
        });
        const int r_beg = std::max(0, int(std::floor(float(wy0) + ac.min_dy - max_lca_px - max_ois - std::fabs(grid_offset_1x))) - 2);
        const int r_end = std::min(sub_H1, int(std::ceil(float(wy0 + th) + ac.max_dy + max_lca_px + max_ois + std::fabs(grid_offset_1x))) + 2);
        const int c_beg = std::max(0, int(std::floor(float(wx0) + ac.min_dx - max_lca_px - max_ois - std::fabs(grid_offset_1x))) - 2);
        const int c_end = std::min(W1, int(std::ceil(float(wx0 + tw) + ac.max_dx + max_lca_px + max_ois + std::fabs(grid_offset_1x))) + 2);
        if (r_beg >= r_end || c_beg >= c_end) continue;

        const float* __restrict rframe = raw_frames[size_t(ac.idx)].data();
        const uint8_t* __restrict cptr = (raw_censored && size_t(ac.idx) < raw_censored->size() &&
                                          (*raw_censored)[size_t(ac.idx)].size() == n1_band)
            ? (*raw_censored)[size_t(ac.idx)].data()
            : nullptr;
        const float* __restrict mwp = (ac.idx > 0 && !ac.unit_mw) ? mw_half[size_t(ac.idx)].data() : nullptr;
        const bool has_ois_f = (max_ois > 1e-8f);

        const int sb=(g==0)?r_beg:std::max(r_beg,wy0+first-halo);
        const int se=(g+1==groups)?r_end:std::min(r_end,wy0+last+halo);
        for (int r = sb; r < se; ++r) {
            const uint8_t* rcfa = cfa6x6[(r + by6) % 6];
            const size_t row_off = size_t(r) * size_t(W1);
            for(int span=c_beg;span<c_end;span+=32){
              const int span_end=std::min(c_end,span+32);
              bool idmap=(!has_lca && !has_ois_f && grid_offset_1x==0.f &&
                 std::max(W1,sub_H1)<(1<<21) && (ac.const_flow?(ac.min_dx==0.f&&ac.min_dy==0.f):true));
              if(idmap&&!ac.const_flow){
                if(size_t(ac.idx)>=flows_fy.size() || flows_fy[ac.idx].size()!=nh_band)idmap=false;
                else{
                    const int hy=std::min(r/2,sub_H1/2-1),hy1=std::min(hy+1,sub_H1/2-1),w2=W1/2;
                    uint32_t bits=0;for(int x=std::min(span/2,w2-1);x<=std::min((span_end-1)/2+1,w2-1);++x)
                        for(int j:{hy,hy1}){const size_t z=size_t(j)*w2+x;
                            bits|=std::bit_cast<uint32_t>(flows_fy[ac.idx][z])|std::bit_cast<uint32_t>(flows_fx[ac.idx][z]);}
                    idmap=(bits<<1)==0;
                }
              }
              if(idmap){
                const int yy=r-wy0;if(yy<first||yy>=last)continue;
                for(int c=std::max(span,wx0);c<std::min(span_end,wx0+tw);c++){
                    const size_t at=row_off+c;if(cptr&&cptr[at])continue;
                    const float v=rframe[at];if(!std::isfinite(v)||v<=-.08f||v>=ac.sat)continue;
                    const int col=rcfa[c%6];if(col>2)continue;
                    float weight=ac.rel_w;if(mwp){weight*=detail::clamp_v(bilerp_half(mwp,.5f*r,.5f*c),0.f,1.f);if(weight<=0.f)continue;}
                    auto& pl=planes[16*col];if(pl.empty()){pl.resize(size_t(nr)*tw);active_x[col*4]|=1u;}
                    const int xx=c-wx0;MZ& q=pl[size_t(yy-first)*tw+xx];q.m+=weight;q.z+=weight*v;
                    cov[f][size_t(yy)*tw+xx]+=weight;
                    if(col!=1){auto& vt=dst.tiles[size_t(yy/B-first/B)*bank.nt_x+xx/B][col/2];
                        if(vt.empty())vt.reserve(size_t(B*B/4)*bank.fold_frame_counts[f]);
                        vt.push_back({float(xx),float(yy),v,weight});}
                }
                continue;
              }
              for (int c = span; c < span_end; ++c) {
                const size_t pidx = row_off + size_t(c);
                if (cptr && cptr[pidx]) continue;
                const float v = rframe[pidx];
                if (!std::isfinite(v) || v <= -0.08f || v >= ac.sat) continue;

                float yb = float(r), xb = float(c);
                if (ac.idx > 0 && nh_band > 0u && size_t(ac.idx) < flows_fy.size() &&
                    flows_fy[size_t(ac.idx)].size() == nh_band) {
                    if (ac.const_flow) {
                        yb = float(r) - ac.min_dy;
                        xb = float(c) - ac.min_dx;
                    } else {
                        invert_flow_px(ac.idx, float(r), float(c), yb, xb);
                    }
                    if (yb < -1.0f || yb > float(sub_H1) + 1.0f || xb < -1.0f || xb > float(W1) + 1.0f) continue;
                }

                float w = ac.rel_w;
                if (mwp) {
                    w *= detail::clamp_v(bilerp_half(mwp, 0.5f * yb, 0.5f * xb), 0.0f, 1.0f);
                    if (w <= 0.0f) continue;
                }

                const uint8_t ch = rcfa[c % 6];
                if (ch > 2u) continue;
                float ry = yb, rx = xb;
                if (ch != 1u && (has_lca || has_ois_f)) {
                    const int b_idx = (ch == 2u) ? 1 : 0;
                    float lca_dy = 0.0f, lca_dx = 0.0f;
                    if (has_lca) {
                        const float dyc = yb - opt_cy_1x;
                        const float dxc = xb - opt_cx_1x;
                        const float rn = (dxc * inv_opt_r_1x) * (dxc * inv_opt_r_1x) +
                                         (dyc * inv_opt_r_1x) * (dyc * inv_opt_r_1x);
                        const float lca = (b_idx == 0) ? (lca0 + lca1 * rn) : (lca2 + lca3 * rn);
                        lca_dy = lca * dyc;
                        lca_dx = lca * dxc;
                    }
                    ry -= lca_dy + ac.ois[b_idx * 2];
                    rx -= lca_dx + ac.ois[b_idx * 2 + 1];
                }
                ry -= grid_offset_1x + float(wy0);
                rx -= grid_offset_1x + float(wx0);

                const int yy_q = int(std::rint(float(RawRbSubgridBank::kQ) * ry));
                const int xx_q = int(std::rint(float(RawRbSubgridBank::kQ) * rx));
                if (unsigned(yy_q) >= unsigned(bank.Hq) || unsigned(xx_q) >= unsigned(bank.Wq)) continue;


                    const int qy=yy_q>>2;
                    const int iy1=detail::clamp_v(int(std::rint(ry)),0,th-1);
                    const int ty=detail::clamp_v(int(ry)/B,0,bank.nt_y-1);
                    const int qg=qy/grain,ig=iy1/grain,tg=ty/(grain/B);
                    if(qg!=g || ig!=g || (ch!=1u&&tg!=g)){
                        const int nominal=detail::clamp_v(r-wy0,0,th-1)/grain;
                        if(nominal==g){
                            auto sees=[&](int owner){return (owner==0 || r>=wy0+owner*grain-halo) &&
                                (owner+1==groups || r<wy0+(owner+1)*grain+halo);};
                            if(!sees(qg)||!sees(ig)||(ch!=1u&&!sees(tg)))good.store(false,std::memory_order_relaxed);
                        }
                    }
                    if(qg==g){
                        const int py=yy_q&3,px=xx_q&3,slot=(int(ch)*4+py)*4+px;
                        auto& p=planes[slot];if(p.empty()){
                            p.resize(size_t(nr)*tw);active_x[slot/4]|=1u<<px;
                        }
                        auto& z=p[size_t(qy-first)*tw+(unsigned(xx_q)>>2)];z.m+=w;z.z+=w*v;
                    }
                    if(ig==g){int ix1=detail::clamp_v(int(std::rint(rx)),0,tw-1);
                        cov[f][size_t(iy1)*tw+ix1]+=w;}
                    if(ch!=1u&&tg==g){
                        const int tx=detail::clamp_v(int(rx)/B,0,bank.nt_x-1);
                        auto& v0=dst.tiles[size_t(ty-first/B)*bank.nt_x+tx][ch/2];
                        if(v0.empty())v0.reserve(size_t(B*B/4)*bank.fold_frame_counts[f]);
                        v0.push_back({rx,ry,v,w});
                    }
                }
            }
            }
        }
                for(int c=0;c<3;++c){
                    auto& rr=dst.rows[c];rr.offsets.resize(size_t(4*nr)+1);
                    rr.cells.reserve(size_t(nr)*tw/(c==1?2:4));
                    for(int yy=0;yy<4*nr;++yy){
                        int k=c*4+(yy&3);unsigned mask=active_x[k];
                        const size_t base=size_t(yy>>2)*tw;
                        if(mask&&!(mask&(mask-1))){
                            const int px=std::countr_zero(mask);const auto* row=planes[k*4+px].data()+base;
                            for(int x=0;x<tw;++x){const auto& z=row[x];if(!(z.m<=0.f))rr.cells.push_back({uint32_t(4*x+px),z.m,z.z});}
                        }else if(mask){
                            const MZ* p[4]{};
                            for(int i=0;i<4;++i)if(mask&(1u<<i))p[i]=planes[k*4+i].data()+base;
                            for(int x=0;x<tw;++x)for(int i=0;i<4;++i)if(p[i]&&!(p[i][x].m<=0.f))
                                rr.cells.push_back({uint32_t(4*x+i),p[i][x].m,p[i][x].z});
                        }
                        rr.offsets[size_t(yy)+1]=rr.cells.size();
                    }
                }
            }
        },1);
        if(good.load(std::memory_order_relaxed)){
            bank.packed=true;bank.slabbed=true;bank.min_cov_1x.resize(size_t(th)*tw);
            for(int f=0;f<2;++f){
                for(int c=0;c<3;++c){
                    auto& target=c==1?bank.green_rows[f]:bank.rb_rows[f][c/2];
                    target.offsets.resize(size_t(bank.Hq)+1);size_t p=0;
                    for(int g=0;g<groups;++g){const int y0=g*grain*4;auto& rr=parts[f*groups+g].rows[c];
                        for(size_t i=0;i+1<rr.offsets.size();++i)target.offsets[y0+i]=p+rr.offsets[i];
                        p+=rr.cells.size();}
                    target.offsets[bank.Hq]=p;target.cells.resize(p);
                }
                for(int j=0;j<2;++j){
                    auto& of=bank.tile_offsets[f][j];size_t p=0,n=0;
                    for(int g=0;g<groups;++g)for(auto& tile:parts[f*groups+g].tiles){
                        of[n++]=uint32_t(p);p+=tile[j].size();}
                    of[n]=uint32_t(p);bank.samples[f][j].resize(p);
                }
            }
            detail::parallel_rows(2*groups,gather_threads,[&](int lo,int hi){for(int id=lo;id<hi;++id){
                int f=id/groups,g=id%groups;auto& part=parts[id];const int y0=g*grain;
                for(int c=0;c<3;++c){auto& rr=part.rows[c].cells;
                    auto& target=c==1?bank.green_rows[f]:bank.rb_rows[f][c/2];
                    if(!rr.empty())std::memcpy(target.cells.data()+target.offsets[y0*4],rr.data(),rr.size()*sizeof(Cell));
                    std::vector<Cell>().swap(rr);
                }
                for(size_t i=0;i<part.tiles.size();++i)for(int j=0;j<2;++j){
                    auto& v=part.tiles[i][j];size_t tid=size_t(y0/B)*bank.nt_x+i;
                    if(!v.empty())std::memcpy(bank.samples[f][j].data()+bank.tile_offsets[f][j][tid],v.data(),v.size()*sizeof(RawRbSample));
                    std::vector<RawRbSample>().swap(v);
                }
                if(!f)for(size_t i=size_t(y0)*tw;i<size_t(std::min(y0+grain,th))*tw;++i)
                    bank.min_cov_1x[i]=std::min(cov[0][i],cov[1][i]);
            }},1);
            return bank;
        }
    }

    std::array<std::array<std::vector<RawRbSample>, 2>, 2> temp_rb;
    for (int h = 0; h < 2; ++h)
        for (int rb = 0; rb < 2; ++rb)
            temp_rb[size_t(h)][size_t(rb)].reserve(size_t(th) * size_t(tw) * size_t(bank.fold_frame_counts[size_t(h)]) / 3u + 64u);

    std::array<std::array<std::vector<uint32_t>, 2>, 2> counts;
    for (int h = 0; h < 2; ++h)
        for (int rb = 0; rb < 2; ++rb)
            counts[size_t(h)][size_t(rb)].assign(n_tiles, 0u);

    std::array<std::vector<float>, 2> cov_half = {
        std::vector<float>(size_t(th) * size_t(tw), 0.0f),
        std::vector<float>(size_t(th) * size_t(tw), 0.0f),
    };
    const int by6 = ((band_origin_y % 6) + 6) % 6;

    detail::parallel_rows(2,gather_threads,[&](int first,int last) {
    for(int fold=first;fold<last;++fold) for (const auto& ac : active) {
        if(ac.half!=fold) continue;
        const float max_ois = std::max({
            std::fabs(ac.ois[0]), std::fabs(ac.ois[1]),
            std::fabs(ac.ois[2]), std::fabs(ac.ois[3])
        });
        const int r_beg = std::max(0, int(std::floor(float(wy0) + ac.min_dy - max_lca_px - max_ois - std::fabs(grid_offset_1x))) - 2);
        const int r_end = std::min(sub_H1, int(std::ceil(float(wy0 + th) + ac.max_dy + max_lca_px + max_ois + std::fabs(grid_offset_1x))) + 2);
        const int c_beg = std::max(0, int(std::floor(float(wx0) + ac.min_dx - max_lca_px - max_ois - std::fabs(grid_offset_1x))) - 2);
        const int c_end = std::min(W1, int(std::ceil(float(wx0 + tw) + ac.max_dx + max_lca_px + max_ois + std::fabs(grid_offset_1x))) + 2);
        if (r_beg >= r_end || c_beg >= c_end) continue;

        const float* __restrict rframe = raw_frames[size_t(ac.idx)].data();
        const uint8_t* __restrict cptr = (raw_censored && size_t(ac.idx) < raw_censored->size() &&
                                          (*raw_censored)[size_t(ac.idx)].size() == n1_band)
            ? (*raw_censored)[size_t(ac.idx)].data()
            : nullptr;
        const float* __restrict mwp = (ac.idx > 0 && !ac.unit_mw) ? mw_half[size_t(ac.idx)].data() : nullptr;
        float* __restrict mf = bank.mass[size_t(ac.half)].data();
        float* __restrict zf = bank.signal[size_t(ac.half)].data();
        float* __restrict cf = cov_half[size_t(ac.half)].data();
        const bool has_ois_f = (max_ois > 1e-8f);

        for (int r = r_beg; r < r_end; ++r) {
            const uint8_t* rcfa = cfa6x6[(r + by6) % 6];
            const size_t row_off = size_t(r) * size_t(W1);
            for (int c = c_beg; c < c_end; ++c) {
                const size_t pidx = row_off + size_t(c);
                if (cptr && cptr[pidx]) continue;
                const float v = rframe[pidx];
                if (!std::isfinite(v) || v <= -0.08f || v >= ac.sat) continue;

                float yb = float(r), xb = float(c);
                if (ac.idx > 0 && nh_band > 0u && size_t(ac.idx) < flows_fy.size() &&
                    flows_fy[size_t(ac.idx)].size() == nh_band) {
                    if (ac.const_flow) {
                        yb = float(r) - ac.min_dy;
                        xb = float(c) - ac.min_dx;
                    } else {
                        invert_flow_px(ac.idx, float(r), float(c), yb, xb);
                    }
                    if (yb < -1.0f || yb > float(sub_H1) + 1.0f || xb < -1.0f || xb > float(W1) + 1.0f) continue;
                }

                float w = ac.rel_w;
                if (mwp) {
                    w *= detail::clamp_v(bilerp_half(mwp, 0.5f * yb, 0.5f * xb), 0.0f, 1.0f);
                    if (w <= 0.0f) continue;
                }

                const uint8_t ch = rcfa[c % 6];
                if (ch > 2u) continue;
                float ry = yb, rx = xb;
                if (ch != 1u && (has_lca || has_ois_f)) {
                    const int b_idx = (ch == 2u) ? 1 : 0;
                    float lca_dy = 0.0f, lca_dx = 0.0f;
                    if (has_lca) {
                        const float dyc = yb - opt_cy_1x;
                        const float dxc = xb - opt_cx_1x;
                        const float rn = (dxc * inv_opt_r_1x) * (dxc * inv_opt_r_1x) +
                                         (dyc * inv_opt_r_1x) * (dyc * inv_opt_r_1x);
                        const float lca = (b_idx == 0) ? (lca0 + lca1 * rn) : (lca2 + lca3 * rn);
                        lca_dy = lca * dyc;
                        lca_dx = lca * dxc;
                    }
                    ry -= lca_dy + ac.ois[b_idx * 2];
                    rx -= lca_dx + ac.ois[b_idx * 2 + 1];
                }
                ry -= grid_offset_1x + float(wy0);
                rx -= grid_offset_1x + float(wx0);

                const int yy_q = int(std::rint(float(RawRbSubgridBank::kQ) * ry));
                const int xx_q = int(std::rint(float(RawRbSubgridBank::kQ) * rx));
                if (unsigned(yy_q) >= unsigned(bank.Hq) || unsigned(xx_q) >= unsigned(bank.Wq)) continue;

                const size_t qidx = (size_t(yy_q) * size_t(bank.Wq) + size_t(xx_q)) * 3u + size_t(ch);
                if(build_slab){
                    const uint32_t at=uint32_t((size_t(yy_q%QROWS)*bank.Wq+xx_q)*3u+ch);
                    deposits[ac.half][yy_q/QROWS].push_back({at,w,v});
                } else {
                mf[qidx] += w;
                zf[qidx] += w * v;
                }
                const int iy1 = detail::clamp_v(int(std::rint(ry)), 0, th - 1);
                const int ix1 = detail::clamp_v(int(std::rint(rx)), 0, tw - 1);
                cf[size_t(iy1) * size_t(tw) + size_t(ix1)] += w;

                if (ch == 0u || ch == 2u) {
                    const int rb = (ch == 0u) ? 0 : 1;
                    const int ty = detail::clamp_v(int(ry) / RawRbSubgridBank::kTile, 0, bank.nt_y - 1);
                    const int tx = detail::clamp_v(int(rx) / RawRbSubgridBank::kTile, 0, bank.nt_x - 1);
                    ++counts[size_t(ac.half)][size_t(rb)][size_t(ty) * size_t(bank.nt_x) + size_t(tx)];
                    temp_rb[size_t(ac.half)][size_t(rb)].push_back(RawRbSample{rx, ry, v, w});
                }
            }
        }
    }

    },1);

    for (int h = 0; h < 2; ++h) {
        for (int rb = 0; rb < 2; ++rb) {
            auto& off = bank.tile_offsets[size_t(h)][size_t(rb)];
            uint32_t sum = 0u;
            for (size_t t = 0; t < n_tiles; ++t) {
                off[t] = sum;
                sum += counts[size_t(h)][size_t(rb)][t];
            }
            off[n_tiles] = sum;
            auto& dst_s = bank.samples[size_t(h)][size_t(rb)];
            dst_s.resize(size_t(sum));
            std::vector<uint32_t> cur = off;
            for (const auto& s : temp_rb[size_t(h)][size_t(rb)]) {
                const int ty = detail::clamp_v(int(s.ry) / RawRbSubgridBank::kTile, 0, bank.nt_y - 1);
                const int tx = detail::clamp_v(int(s.rx) / RawRbSubgridBank::kTile, 0, bank.nt_x - 1);
                const size_t tid = size_t(ty) * size_t(bank.nt_x) + size_t(tx);
                dst_s[cur[tid]++] = s;
            }
        }
    }

    if(build_slab) {
        bank.packed=true;bank.slabbed=true;
        for(int fold=0;fold<2;++fold) {
            RawRbSubgridBank::RowList* ls[]={&bank.rb_rows[fold][0],&bank.green_rows[fold],&bank.rb_rows[fold][1]};
            for(auto* list:ls)list->offsets.resize(size_t(bank.Hq)+1);
            std::vector<float> m,z;
            for(int ty=0;ty<ns;++ty) {
                const int begin=ty*QROWS,end=std::min(begin+QROWS,bank.Hq);
                const size_t sz=size_t(end-begin)*bank.Wq*3;
                m.assign(sz,0.f);z.assign(sz,0.f);
                for(const auto& a:deposits[fold][ty]){
                    m[a.local]+=a.w; z[a.local]+=a.w*a.v;
                }
                std::vector<Deposit>().swap(deposits[fold][ty]);
                for(int y=begin;y<end;++y){
                    for(int x=0;x<bank.Wq;++x){
                        const size_t q=(size_t(y-begin)*bank.Wq+x)*3;
                        for(int c=0;c<3;++c)if(!(m[q+c]<=0.f))
                            ls[c]->cells.push_back({uint32_t(x),m[q+c],z[q+c]});
                    }
                    for(auto* list:ls)list->offsets[size_t(y)+1]=list->cells.size();
                }
            }
        }
    }
    bank.min_cov_1x.resize(size_t(th) * size_t(tw));
    for (size_t i = 0; i < bank.min_cov_1x.size(); ++i) {
        bank.min_cov_1x[i] = std::min(cov_half[0][i], cov_half[1][i]);
    }
    return bank;
}

inline void synthesize_twofold_rgb_1x_from_bank(
    const RawRbSubgridBank& bank,
    std::vector<float>& shot_a_hwc3,
    std::vector<float>& shot_b_hwc3,
    int n_threads = 1
) {
    if (bank.H1 <= 0 || bank.W1 <= 0) return;
    detail::lattice_1x_from_subgrid(
        bank.mass[0].data(), bank.signal[0].data(), bank.H1, bank.W1, 0.75, shot_a_hwc3, n_threads);
    detail::lattice_1x_from_subgrid(
        bank.mass[1].data(), bank.signal[1].data(), bank.H1, bank.W1, 0.75, shot_b_hwc3, n_threads);
}

namespace raw_peaks {
// Exact 3-level MSD order statistics in the inner rectangle. Shrink the final
// scalar range monotonically (sqrt is monotone), not the signal precision.
template<class Read>
inline float rank_rect(int H,int W,int my,int mx,int threads,bool root,Read get) {
    const int h=H-2*my,w=W-2*mx, nt=std::clamp(threads,1,std::max(1,h/8));
    const size_t n=size_t(h)*w;if(n==0)return 0.f;
    struct Bin {alignas(64) uint32_t q[2][2048]{};bool bad=false;};
    std::vector<Bin> bins(nt);
    uint32_t prefix[2]{};size_t ranks[2]{(n-1)/2,n/2};uint32_t mask=0;
    for(int pass=0;pass<3;++pass){
        const int shift=(pass==0?21:(pass==1?10:0)),len=(pass<2?2048:1024);
        const bool dual=prefix[0]!=prefix[1];
        detail::parallel_rows(nt,nt,[&](int lo,int hi){for(int t=lo;t<hi;++t){
            auto& b=bins[t];std::memset(b.q,0,sizeof(b.q));
            for(int y=my+t*h/nt;y<my+(t+1)*h/nt;++y){
                const size_t iy=size_t(y)*W;
                for(int x=mx;x<W-mx;++x){
                    const uint32_t u=std::bit_cast<uint32_t>(get(iy+x));
                    if(pass==0 && u>=0x7f800000u)b.bad=true;
                    const uint32_t h0=u&mask,ix=(u>>shift)&(len-1);
                    if(h0==prefix[0])++b.q[0][ix];
                    else if(dual && h0==prefix[1])++b.q[1][ix];
                }
            }
        }},1);
        if(pass==0 && std::any_of(bins.begin(),bins.end(),[](const auto& b){return b.bad;})){
            std::vector<float> v;v.reserve(n);
            for(int y=my;y<H-my;++y)for(int x=mx;x<W-mx;++x){float q=get(size_t(y)*W+x);v.push_back(root?std::sqrt(q):q);}
            return detail::median_inplace(v);
        }
        for(int axis=0;axis<2;++axis) {
            const int plane=dual?axis:0;
            for(int i=0;i<len;++i){
                size_t count=0;for(const auto& b:bins)count+=b.q[plane][i];
                if(ranks[axis]<count){prefix[axis]|=uint32_t(i)<<shift;break;}
                ranks[axis]-=count;
            }
        }
        mask|=uint32_t(len-1)<<shift;
    }
    float a=std::bit_cast<float>(prefix[0]),b=std::bit_cast<float>(prefix[1]);
    if(root){a=std::sqrt(a);b=std::sqrt(b);}
    return (n&1u)?b:.5f*(a+b);
}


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

// Sample exactly one output phase of frozen Q4 Lanczos. The integer phase is
// just the unaltered guide. Fractional phases round the horizontal half first.
inline void mf_phase_guide(const float* src,int h,int w,int phase,std::vector<float>& result,std::vector<float>& tmp,int nt){
    const int px=phase&3,py=phase>>2;const auto& lp=detail::lanczos4_q4();
    const float* input=src;
    if(px){tmp.resize(size_t(h)*w);detail::parallel_rows(h,nt,[&](int y0,int y1){
        for(int y=y0;y<y1;++y){const float* row=src+size_t(y)*w;float* o=tmp.data()+size_t(y)*w;
            for(int x=0;x<w;++x){float z=0.f;for(int k=0;k<8;++k)z+=lp.w[px][k]*row[detail::idx_reflect101(x+k-3,w)];o[x]=z;}
        }});input=tmp.data();}
    result.resize(size_t(h)*w);
    if(!py){std::copy_n(input,result.size(),result.data());return;}
    detail::parallel_rows(h,nt,[&](int y0,int y1){for(int y=y0;y<y1;++y){
        const float* row[8];for(int k=0;k<8;++k)row[k]=input+size_t(detail::idx_reflect101(y+k-3,h))*w;
        for(int x=0;x<w;++x){float z=0.f;for(int k=0;k<8;++k)z+=lp.w[py][k]*row[k][x];result[size_t(y)*w+x]=z;}
    }});
}

struct PairGuide {std::array<std::vector<float>,2> green,blue;};
inline std::vector<RawPeakEvent> search_twofold(
    const float* shot_a_hwc3, const float* shot_b_hwc3,
    const float* valid_cov_1x,
    int scale, const float* master_hwc3,
    const RawRbSubgridBank& bank, int ch, int n_threads = 1, PairGuide* pair=nullptr
) {
    (void)scale;
    (void)master_hwc3;
    std::vector<RawPeakEvent> events;
    if ((ch != 0 && ch != 2) || bank.H1 < 24 || bank.W1 < 24) return events;

    const int H1 = bank.H1, W1 = bank.W1;
    const int Hq = bank.Hq, Wq = bank.Wq;
    const int Hh2 = H1 * 2, Wh2 = W1 * 2;
    if (Hh2 <= 44 || Wh2 <= 44) return events;

    std::vector<float> synth_a, synth_b;
    if (!shot_a_hwc3 || !shot_b_hwc3) {
        synthesize_twofold_rgb_1x_from_bank(bank, synth_a, synth_b, n_threads);
        if (!shot_a_hwc3) shot_a_hwc3 = synth_a.data();
        if (!shot_b_hwc3) shot_b_hwc3 = synth_b.data();
    }

    const size_t n1 = size_t(H1) * size_t(W1);
    const size_t n1_3 = n1 * 3u;
    const float* shots[2] = {shot_a_hwc3, shot_b_hwc3};

    const bool reuse=pair && ch==2 && pair->green[0].size()==n1 && pair->green[1].size()==n1;
    const bool save=pair && ch==0;
    const size_t nz=reuse?0:n1_3;
    std::vector<float> b13(nz),b48(nz),scratch,ker;
    std::array<std::vector<float>, 2> gg{std::vector<float>(reuse?0:n1), std::vector<float>(reuse?0:n1)};
    std::array<std::vector<float>, 2> cc{std::vector<float>(reuse?0:n1), std::vector<float>(reuse?0:n1)};
    for (int j = 0; j < 2; ++j) {
        if(reuse){gg[j]=std::move(pair->green[j]);cc[j]=std::move(pair->blue[j]);continue;}
        if(save)pair->blue[j].resize(n1);
        detail::gauss_reflect<3>(shots[j], b13.data(), H1, W1, 1.3, scratch, ker, n_threads);
        detail::gauss_reflect<3>(shots[j], b48.data(), H1, W1, 4.8, scratch, ker, n_threads);
        detail::parallel_rows(H1,n_threads,[&](int lo,int hi){for(size_t p=size_t(lo)*W1;p<size_t(hi)*W1;++p){
            gg[size_t(j)][p] = b13[p * 3u + 1u] - b48[p * 3u + 1u];
            cc[size_t(j)][p] = b13[p * 3u + size_t(ch)] - b48[p * 3u + size_t(ch)];
            if(save)pair->blue[j][p]=b13[p*3u+2]-b48[p*3u+2];
        }});
    }

    std::vector<float> cross_in(n1 * 3u), cross_sm(n1 * 3u), beta_1x(n1);
    detail::parallel_rows(H1,n_threads,[&](int lo,int hi){for(size_t p=size_t(lo)*W1;p<size_t(hi)*W1;++p){
        cross_in[p * 3u + 0u] = 0.5f * (gg[0][p] * cc[1][p] + gg[1][p] * cc[0][p]);
        cross_in[p * 3u + 1u] = gg[0][p] * gg[1][p];
        const float dg = gg[0][p] - gg[1][p];
        cross_in[p * 3u + 2u] = dg * dg;
    }});
    detail::gauss_reflect<3>(cross_in.data(), cross_sm.data(), H1, W1, 8.0, scratch, ker, n_threads);
    detail::parallel_rows(H1,n_threads,[&](int lo,int hi){for(size_t p=size_t(lo)*W1;p<size_t(hi)*W1;++p){
        const float num = cross_sm[p * 3u + 0u];
        const float den = std::max(1e-9f, cross_sm[p * 3u + 1u] + 0.15f * cross_sm[p * 3u + 2u] + 1e-7f);
        beta_1x[p] = detail::clamp_v(num / den, -2.5f, 2.5f);
    }});

    int axes[2]{-1,-1};size_t expected[2]{};
    const bool compact=mf_native_axes(bank,ch,axes,expected,n_threads);
    std::array<std::vector<MfException>,2> extra;
    // Interleaved [res, mass] per half on Q=4 grid -> single strided Gaussian pass blurs both simultaneously
    int step[2]{1,1},px[2]{},py[2]{},cw[2]{Wq,Wq},lp[2]{};
    size_t sizes[2]{size_t(Hq)*Wq,size_t(Hq)*Wq};
    if(compact)for(int j=0;j<2;++j){step[j]=axes[j]>>8;px[j]=(axes[j]&255)%step[j];py[j]=(axes[j]&255)/step[j];
        cw[j]=(Wq-1-px[j])/step[j]+1;sizes[j]=size_t(cw[j])*((Hq-1-py[j])/step[j]+1);
        lp[j]=(py[j]&3)*4+(px[j]&3);}
    // All six beta input/band rasters precede the per-colour search; release
    // them before coefficient/rank allocation, for both routing branches.
    std::vector<float>().swap(b13);std::vector<float>().swap(b48);std::vector<float>().swap(cross_in);std::vector<float>().swap(cross_sm);
    if(save)for(int j=0;j<2;++j)pair->green[j]=std::move(gg[j]);
    for(auto& v:gg)std::vector<float>().swap(v);
    for(auto& v:cc)std::vector<float>().swap(v);
    const bool rows=bank.packed && !compact && size_t(H1)*W1>=65536;
    std::array<std::vector<RawRbSubgridBank::RawCell>,2> sparse;
    std::array<std::vector<float>,2> rm_q{
        std::vector<float>(rows?0:sizes[0]*2,0.f),
        std::vector<float>(rows?0:sizes[1]*2,0.f)
    };
    std::vector<float> g_1x(n1), g_lp(n1), c_1x(n1), level_1x(n1), guide_q;

    for (int j = 0; j < 2; ++j) {
        detail::parallel_rows(H1,n_threads,[&](int lo,int hi){for(size_t p=size_t(lo)*W1;p<size_t(hi)*W1;++p){
            g_1x[p] = shots[j][p * 3u + 1u];
            c_1x[p] = shots[j][p * 3u + size_t(ch)];
        }});
        detail::gauss_reflect<1>(g_1x.data(), g_lp.data(), H1, W1, 5.0, scratch, ker, n_threads);
        for (size_t p = 0; p < n1; ++p) g_1x[p] -= g_lp[p];
        if(compact){
            if(lp[j]!=0)mf_phase_guide(g_1x.data(),H1,W1,lp[j],guide_q,scratch,n_threads);
        }else if(!rows)detail::upsample_lanczos4_q4_1ch(g_1x.data(), H1, W1, guide_q, scratch, n_threads);
        detail::gauss_reflect<1>(c_1x.data(), level_1x.data(), H1, W1, 5.0, scratch, ker, n_threads);

        if(bank.packed) {
            const auto& rr=bank.rb_rows[size_t(j)][ch/2];
            if(rows){
                sparse[j].resize(rr.cells.size());
                const auto& lp=detail::lanczos4_q4();
                detail::parallel_rows(H1,n_threads,[&](int lo,int hi){
                    int tags[8]={-1,-1,-1,-1,-1,-1,-1,-1};
                    std::vector<float> ring(size_t(Wq)*8);
                    auto row=[&](int ry){
                        const int slot=ry&7;float* t=ring.data()+size_t(slot)*Wq;
                        if(tags[slot]==ry)return t;
                        tags[slot]=ry;const float* p=g_1x.data()+size_t(ry)*W1;
                        for(int x=0;x<W1;){
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
                            if(x>=3 && x+7<W1){
                                float32x4x4_t pack;pack.val[0]=vld1q_f32(p+x);
                                pack.val[1]=pack.val[2]=pack.val[3]=vdupq_n_f32(0.f);
                                for(int k=0;k<8;k++){auto u=vld1q_f32(p+x+k-3);
                                    for(int f=1;f<4;f++)pack.val[f]=vfmaq_n_f32(pack.val[f],u,lp.w[f][k]);}
                                vst4q_f32(t+4*x,pack);x+=4;
                            }else
#endif
                            {
                                t[x*4]=p[x];for(int f=1;f<4;f++){float z=0.f;
                                    for(int k=0;k<8;k++)z+=lp.w[f][k]*p[detail::idx_reflect101(x+k-3,W1)];
                                    t[4*x+f]=z;}++x;
                            }
                        }
                        return t;
                    };
                    for(int y=lo;y<hi;++y){
                        const float* lr[8];for(int k=0;k<8;++k)lr[k]=row(detail::idx_reflect101(y+k-3,H1));
                        for(int ph=0;ph<4;++ph){const int yq=4*y+ph;const float sy=.25f*float(yq);
                            for(size_t k=rr.offsets[yq];k<rr.offsets[yq+1];++k){
                                const auto& s=rr.cells[k];const int x=s.x;float guide=lr[3][x];
                                if(ph){guide=0.f;for(int k=0;k<8;k++)guide+=lp.w[ph][k]*lr[k][x];}
                                float b[1],l[1];const float sx=.25f*float(x);
                                detail::bilerp_replicate_pixel<1>(beta_1x.data(),H1,W1,sy,sx,b);
                                detail::bilerp_replicate_pixel<1>(level_1x.data(),H1,W1,sy,sx,l);
                                const float mu=l[0]+b[0]*guide;
                                sparse[j][k]={s.x,s.mass,s.signal-s.mass*mu};
                            }
                        }
                    }
                });

                continue;
            }
            std::vector<size_t> ends;
            if(compact&&expected[j]){
                ends.assign(size_t(Hq)+1,0);detail::parallel_rows(Hq,n_threads,[&](int a,int b){
                    for(int y=a;y<b;++y){size_t n=0;
                        if(y%step[j]!=py[j])n=rr.offsets[y+1]-rr.offsets[y];
                        else for(size_t t=rr.offsets[y];t<rr.offsets[y+1];++t)n+=int(rr.cells[t].x%step[j])!=px[j];
                        ends[y+1]=n;}});
                for(int y=0;y<Hq;++y)ends[y+1]+=ends[y];
                extra[j].resize(ends.back());
            }
            float* __restrict dst_rm=rm_q[size_t(j)].data();
            detail::parallel_rows(Hq,n_threads,[&](int lo,int hi){
                for(int yq=lo;yq<hi;++yq) {
                    const float sy=.25f*float(yq);
                    size_t ex=ends.empty()?0:ends[yq];
                    for(size_t k=rr.offsets[yq];k<rr.offsets[yq+1];++k) {
                        const auto& s=rr.cells[k];
                        const size_t native=size_t(yq>>2)*W1+(s.x>>2);
                        const size_t qi=compact?(size_t(yq/step[j])*cw[j]+s.x/step[j]):(size_t(yq)*Wq+s.x);
                        const float sx=.25f*float(s.x);float b_val[1],l_val[1];
                        detail::bilerp_replicate_pixel<1>(beta_1x.data(),H1,W1,sy,sx,b_val);
                        detail::bilerp_replicate_pixel<1>(level_1x.data(),H1,W1,sy,sx,l_val);
                        bool residual_site=!ends.empty()&&(yq%step[j]!=py[j]||int(s.x%step[j])!=px[j]);
                        const float vguide=residual_site?mf_exception_guide(g_1x.data(),H1,W1,yq,int(s.x)):
                            (compact?(lp[j]?guide_q[native]:g_1x[native]):guide_q[qi]);
                        const float mu=l_val[0]+b_val[0]*vguide;
                        if(residual_site){extra[j][ex++]={int(s.x),yq,s.signal-s.mass*mu,s.mass};}
                        else {dst_rm[qi*2]=s.signal-s.mass*mu;dst_rm[qi*2+1]=s.mass;}
                    }
                }
            });
            continue;
        }
        const float* __restrict mq = bank.mass[size_t(j)].data();
        const float* __restrict zq = bank.signal[size_t(j)].data();
        float* __restrict dst_rm = rm_q[size_t(j)].data();

        detail::parallel_rows(Hq, n_threads, [&](int yq0, int yq1) {
            for (int yq = yq0; yq < yq1; ++yq) {
                const float sy = 0.25f * float(yq);
                for (int xq = 0; xq < Wq; ++xq) {
                    const size_t qi = size_t(yq) * size_t(Wq) + size_t(xq);
                    const float m = mq[qi * 3u + size_t(ch)];
                    if (m <= 0.0f) continue;
                    const float sx = 0.25f * float(xq);
                    float b_val[1], l_val[1];
                    detail::bilerp_replicate_pixel<1>(beta_1x.data(), H1, W1, sy, sx, b_val);
                    detail::bilerp_replicate_pixel<1>(level_1x.data(), H1, W1, sy, sx, l_val);
                    const float mu = l_val[0] + b_val[0] * guide_q[qi];
                    dst_rm[qi * 2u + 0u] = zq[qi * 3u + size_t(ch)] - m * mu;
                    dst_rm[qi * 2u + 1u] = m;
                }
            }
        });
    }

    std::vector<float>().swap(g_1x);std::vector<float>().swap(g_lp);std::vector<float>().swap(c_1x);
    std::vector<float>().swap(level_1x);std::vector<float>().swap(guide_q);std::vector<float>().swap(beta_1x);std::vector<float>().swap(scratch);
    const size_t nh2 = size_t(Hh2) * size_t(Wh2);
    std::vector<float> pwr(nh2, 0.0f), null_pwr(nh2, 0.0f), sign_map(nh2, 0.0f);
    std::vector<uint8_t> kind_map(nh2, 0u);
    std::vector<float> sk[9],vk;const float* kw9[9];int kr9[9];
    for(int si=0;si<3;++si)for(int j=0;j<3;++j){const int id=si*3+j;
        detail::make_cv_gaussian_kernel(detail::kPeakRadii[si]*double(4*(j+1)),sk[id]);
        kw9[id]=sk[id].data();kr9[id]=int(sk[id].size()/2);}
    detail::make_cv_gaussian_kernel(22.,vk);
    bool resident=rows?photon_qrows_search(sparse[0].data(),bank.rb_rows[0][ch/2].offsets.data(),
                     sparse[1].data(),bank.rb_rows[1][ch/2].offsets.data(),Hq,Wq,kw9,kr9,vk.data(),int(vk.size()/2),
                     pwr.data(),null_pwr.data(),sign_map.data(),kind_map.data()):compact?niji_mf_mixed_search(rm_q[0].data(),rm_q[1].data(),H1,W1,axes,kw9,kr9,vk.data(),int(vk.size()/2),pwr.data(),null_pwr.data(),sign_map.data(),kind_map.data(),extra[0].data(),extra[0].size(),extra[1].data(),extra[1].size()):
                            niji_mf_search_loop(rm_q[0].data(),rm_q[1].data(),Hq,Wq,kw9,kr9,vk.data(),int(vk.size()/2),
                                           pwr.data(),null_pwr.data(),sign_map.data(),kind_map.data());
    std::fprintf(stderr,"[MfLanding] c=%d compact=%d resident=%d rm_bytes=%zu dense_bytes=%zu\n",ch,int(compact),int(resident),rows?size_t(0):(sizes[0]+sizes[1])*8,size_t(Hq)*Wq*16);
    if(rows){
        std::fprintf(stderr,"[QRows] ch=%d gpu=%d source_bytes=%zu\n",ch,int(resident),(sparse[0].size()+sparse[1].size())*sizeof(RawRbSubgridBank::RawCell));
        for(int f=0;f<2;++f){
            if(!resident){
                rm_q[f].assign(sizes[f]*2,0.f);const auto& offsets=bank.rb_rows[f][ch/2].offsets;
                detail::parallel_rows(Hq,n_threads,[&](int lo,int hi){for(int y=lo;y<hi;y++)for(size_t k=offsets[y];k<offsets[y+1];k++){
                    const auto& v=sparse[f][k];const size_t i=2*(size_t(y)*Wq+v.x);rm_q[f][i]=v.signal;rm_q[f][i+1]=v.mass;}});
            }
            std::vector<RawRbSubgridBank::RawCell>().swap(sparse[f]);
        }
        if(!resident){
            auto clear_scores=[&]{for(auto* p:{&pwr,&null_pwr,&sign_map})std::fill(p->begin(),p->end(),0.f);std::fill(kind_map.begin(),kind_map.end(),0u);};
            clear_scores();resident=niji_mf_search_loop(rm_q[0].data(),rm_q[1].data(),Hq,Wq,kw9,kr9,vk.data(),int(vk.size()/2),
                pwr.data(),null_pwr.data(),sign_map.data(),kind_map.data());
            if(!resident)clear_scores();
        }
    }
    if(compact && !resident){
        // Explicit recovery after GPU failure. Reconstruct the reference
        // coordinate lattice from native residuals before CPU fallback.
        for(int f=0;f<2;++f){
            std::vector<float> expanded(size_t(Hq)*Wq*2,0.f);
            int pyy=py[f],pxx=px[f],st=step[f];int hh=(Hq-1-pyy)/st+1;
            detail::parallel_rows(hh,n_threads,[&](int lo,int hi){for(int y=lo;y<hi;++y)for(int x=0;x<cw[f];++x){
                size_t q=(size_t(y*st+pyy)*Wq+x*st+pxx)*2,n=(size_t(y)*cw[f]+x)*2;
                expanded[q]=rm_q[f][n];expanded[q+1]=rm_q[f][n+1];}});
            for(const auto& v:extra[f]){size_t ii=(size_t(v.y)*Wq+v.x)*2;expanded[ii]=v.residual;expanded[ii+1]=v.mass;}
            rm_q[f].swap(expanded);
        }
        std::fill(pwr.begin(),pwr.end(),0.f);std::fill(null_pwr.begin(),null_pwr.end(),0.f);
        std::fill(sign_map.begin(),sign_map.end(),0.f);std::fill(kind_map.begin(),kind_map.end(),0u);
        resident=niji_mf_search_loop(rm_q[0].data(),rm_q[1].data(),Hq,Wq,kw9,kr9,vk.data(),int(vk.size()/2),
                                     pwr.data(),null_pwr.data(),sign_map.data(),kind_map.data());
        std::fprintf(stderr,"[MfLanding] packed dense retry c=%d resident=%d\n",ch,int(resident));
    }
    if(resident)for(auto& v:rm_q)std::vector<float>().swap(v);
    if(!resident){
    // Re-enter the full ordered CPU path after a device failure, including
    // partially completed radius planes.
    std::fill(pwr.begin(),pwr.end(),0.f);std::fill(null_pwr.begin(),null_pwr.end(),0.f);
    std::fill(sign_map.begin(),sign_map.end(),0.f);std::fill(kind_map.begin(),kind_map.end(),0u);
    std::vector<float> s1(nh2 * 2u), s2(nh2 * 2u), s3(nh2 * 2u);
    std::array<std::vector<float>, 2> resp{std::vector<float>(nh2), std::vector<float>(nh2)};
    std::array<std::vector<float>, 2> m1_half{std::vector<float>(nh2), std::vector<float>(nh2)};
    std::vector<float> inv_m(nh2), half_w2(nh2), var_sm(nh2), med_buf;

    const int my2 = (Hh2 > 56) ? 24 : 0;
    const int mx2 = (Wh2 > 56) ? 24 : 0;

    for (size_t ki = 0; ki < detail::kPeakRadii.size(); ++ki) {
        const double r = detail::kPeakRadii[ki];
        for (int j = 0; j < 2; ++j) {
            std::vector<float> fw[3]; const float* gw[3];int gr[3];
            for(int ff=0;ff<3;++ff) {
                detail::make_cv_gaussian_kernel(double((ff+1)*4)*r,fw[ff]);gw[ff]=fw[ff].data();gr[ff]=int(fw[ff].size()/2);
            }
            if(!niji_mf_q4(rm_q[size_t(j)].data(),Hq,Wq,gw,gr,resp[size_t(j)].data(),m1_half[size_t(j)].data())) {
            detail::gauss_reflect_strided<2>(rm_q[size_t(j)].data(), s1.data(), Hq, Wq, 2, 4.0 * r, scratch, ker, n_threads);
            detail::gauss_reflect_strided<2>(rm_q[size_t(j)].data(), s2.data(), Hq, Wq, 2, 8.0 * r, scratch, ker, n_threads);
            detail::gauss_reflect_strided<2>(rm_q[size_t(j)].data(), s3.data(), Hq, Wq, 2, 12.0 * r, scratch, ker, n_threads);
            for (size_t i = 0; i < nh2; ++i) {
                const float m_a = s1[i * 2u + 1u];
                const float m_b = s2[i * 2u + 1u];
                const float m_c = s3[i * 2u + 1u];
                m1_half[size_t(j)][i] = m_a;
                const float v1 = s1[i * 2u + 0u] / std::max(1e-5f, m_a);
                const float v2 = s2[i * 2u + 0u] / std::max(1e-5f, m_b);
                const float v3 = s3[i * 2u + 0u] / std::max(1e-5f, m_c);
                resp[size_t(j)][i] = v1 - 1.6f * v2 + 0.6f * v3;
            }
            }
        }

        // Calibrate local inverse-mass noise scaling so sparse 2x2 CFA gaps never produce fake SNR spikes
        const float m_typ=std::max(1e-4f,rank_rect(Hh2,Wh2,my2,mx2,n_threads,false,[&](size_t i){return .5f*(m1_half[0][i]+m1_half[1][i]);}));
        const float m_floor = 0.12f * m_typ;
        const float m_gate = 0.15f * m_typ;

        med_buf.clear();
        detail::parallel_rows(Hh2,n_threads,[&](int y0,int y1){for(size_t i=size_t(y0)*Wh2;i<size_t(y1)*Wh2;++i){
            const float im = 0.5f * m_typ * (
                1.0f / std::max(m_floor, m1_half[0][i]) +
                1.0f / std::max(m_floor, m1_half[1][i]));
            inv_m[i] = im;
            const float hf = 0.5f * (resp[0][i] - resp[1][i]);
            const float hw = hf / std::sqrt(im);
            half_w2[i] = hw * hw;
        }});
        const float med_sd=rank_rect(Hh2,Wh2,my2,mx2,n_threads,true,[&](size_t i){return half_w2[i];}) / detail::kNormMad;
        detail::gauss_reflect<1>(half_w2.data(), var_sm.data(), Hh2, Wh2, 22.0, scratch, ker, n_threads);

        detail::parallel_rows(Hh2,n_threads,[&](int y0,int y1){for(size_t i=size_t(y0)*Wh2;i<size_t(y1)*Wh2;++i){
            if (std::min(m1_half[0][i], m1_half[1][i]) < m_gate) continue;
            const float avg = 0.5f * (resp[0][i] + resp[1][i]);
            const float hf = 0.5f * (resp[0][i] - resp[1][i]);
            const float var = (0.58f * med_sd * med_sd + 0.42f * var_sm[i]) * inv_m[i] + 1e-12f;
            const float inv_sd = 1.0f / std::sqrt(var);
            float sc = std::fabs(avg) * inv_sd;
            sc /= std::sqrt(1.0f + std::max(0.0f, (hf * hf) / var - 4.0f) * 0.20f);
            const float n_sc = std::fabs(hf) * inv_sd;
            if (n_sc > null_pwr[i]) null_pwr[i] = n_sc;
            if (sc > pwr[i]) {
                pwr[i] = sc;
                kind_map[i] = uint8_t(ki);
                sign_map[i] = (avg >= 0.0f) ? 1.0f : -1.0f;
            }
        }});
    }

    }
    for(auto& fold:rm_q)std::vector<float>().swap(fold);
    const float* cov_src = valid_cov_1x ? valid_cov_1x : (bank.min_cov_1x.empty() ? nullptr : bank.min_cov_1x.data());
    std::vector<float> cov_bin(n1, 1.0f);
    if (cov_src) {
        for (size_t p = 0; p < n1; ++p) cov_bin[p] = (cov_src[p] > 0.05f) ? 1.0f : 0.0f;
    }

    auto is_peak=[&](const float* plane,size_t idx,float centre) {
        for(int dy=-4;dy<=4;++dy){
            const float* s=plane+ptrdiff_t(idx)+ptrdiff_t(dy)*Wh2-4;
            for(int dx=0;dx<9;++dx)if(s[dx]>centre)return false;
        }return true;
    };
    float max_null_s = 3.5f;
    std::vector<float> row_null(Hh2,3.5f);
    detail::parallel_rows(Hh2,n_threads,[&](int lo,int hi){
    for (int iy = std::max(22,lo); iy < std::min(Hh2-22,hi); ++iy) { float best=3.5f;
        const float sy = 0.5f * float(iy);
        for (int ix = 22; ix < Wh2 - 22; ++ix) {
            const size_t idx = size_t(iy) * size_t(Wh2) + size_t(ix);
            if (!(null_pwr[idx]>best))continue;
            float cv[1];
            detail::bilerp_replicate_pixel<1>(cov_bin.data(), H1, W1, sy, 0.5f * float(ix), cv);
            if (cv[0] > 0.75f && is_peak(null_pwr.data(),idx,null_pwr[idx]))best=null_pwr[idx];
        } row_null[iy]=best;
    }});
    for(float z:row_null)max_null_s=std::max(max_null_s,z);
    auto subpx_off = [](float v0, float vm, float vp) noexcept -> float {
        const float denom = std::min(-1e-4f, vm + vp - 2.0f * v0);
        return detail::clamp_v(0.5f * (vm - vp) / denom, -0.48f, 0.48f);
    };

    std::vector<std::vector<RawPeakEvent>> event_rows(Hh2);
    detail::parallel_rows(Hh2,n_threads,[&](int lo,int hi){
    for (int iy = std::max(22,lo); iy < std::min(Hh2-22,hi); ++iy) {
        const float sy = 0.5f * float(iy);
        for (int ix = 22; ix < Wh2 - 22; ++ix) {
            const size_t idx = size_t(iy) * size_t(Wh2) + size_t(ix);
            const float s = pwr[idx];
            if (s <= 2.65f || !is_peak(pwr.data(),idx,s)) continue;
            float cv[1];
            detail::bilerp_replicate_pixel<1>(cov_bin.data(), H1, W1, sy, 0.5f * float(ix), cv);
            if (cv[0] <= 0.75f) continue;

            const double prob = detail::expit(0.4 * double(s) * double(s) - 5.4);
            if (prob < 0.10) continue;

            const float ox = subpx_off(s, pwr[idx - 1u], pwr[idx + 1u]);
            const float oy = subpx_off(s, pwr[idx - size_t(Wh2)], pwr[idx + size_t(Wh2)]);

            event_rows[iy].push_back(RawPeakEvent{
                0.5f * (float(ix) + ox),
                0.5f * (float(iy) + oy),
                int(kind_map[idx]),
                sign_map[idx],
                float(prob),
                s,
                max_null_s
            });
        }
    }
    });
    for(auto& row:event_rows)events.insert(events.end(),row.begin(),row.end());
    return events;
}

inline std::vector<RawPeakEvent> search(
    const float* folds_4_hwc3, const float* mass_4_hw,
    int scale, const float* master_hwc3,
    const RawRbSubgridBank& bank, int ch, int n_threads = 1
) {
    if (!folds_4_hwc3 || bank.H1 <= 0 || bank.W1 <= 0) return {};
    const size_t n1 = size_t(bank.H1) * size_t(bank.W1);
    const size_t n1_3 = n1 * 3u;
    std::vector<float> shot_a(n1_3), shot_b(n1_3), min_cov(n1, 1.0f);

    const float* f0 = folds_4_hwc3 + 0u * n1_3;
    const float* f1 = folds_4_hwc3 + 1u * n1_3;
    const float* f2 = folds_4_hwc3 + 2u * n1_3;
    const float* f3 = folds_4_hwc3 + 3u * n1_3;

    for (size_t p = 0; p < n1; ++p) {
        float da = 2.0f, db = 2.0f;
        if (mass_4_hw) {
            const float m0 = mass_4_hw[0u * n1 + p];
            const float m1 = mass_4_hw[1u * n1 + p];
            const float m2 = mass_4_hw[2u * n1 + p];
            const float m3 = mass_4_hw[3u * n1 + p];
            da = std::max(1e-8f, m0 + m3);
            db = std::max(1e-8f, m1 + m2);
            min_cov[p] = std::min({m0, m1, m2, m3});
        }
        for (int c = 0; c < 3; ++c) {
            shot_a[p * 3u + c] = (f0[p * 3u + c] + f3[p * 3u + c]) / da;
            shot_b[p * 3u + c] = (f1[p * 3u + c] + f2[p * 3u + c]) / db;
        }
    }
    return search_twofold(
        shot_a.data(), shot_b.data(), min_cov.data(), scale, master_hwc3, bank, ch, n_threads);
}

} // namespace raw_peaks

// De-biased raw-site regression & zero-DC synthesis onto master_hwc3[..., ch] (posterior_detail.py)
inline RawRbPeakStats restore_raw_rb_peaks(
    float* master_hwc3, int Ho, int Wo, int scale,
    const RawRbSubgridBank& bank,
    const float* shot_a_hwc3 = nullptr,
    const float* shot_b_hwc3 = nullptr,
    const float* valid_cov_1x = nullptr,
    const float* pre_manifold_master_hwc3 = nullptr,
    int n_threads = 1,std::array<std::vector<RawPeakEvent>,2>* early=nullptr
) {
    RawRbPeakStats stats{};
    if (!master_hwc3 || (scale != 1 && scale != 2) || bank.H1 < 24 || bank.W1 < 24) return stats;
    if (Ho != bank.H1 * scale || Wo != bank.W1 * scale) return stats;

    std::vector<float> synth_a, synth_b;
    if (!shot_a_hwc3 || !shot_b_hwc3) {
        synthesize_twofold_rgb_1x_from_bank(bank, synth_a, synth_b, n_threads);
        if (!shot_a_hwc3) shot_a_hwc3 = synth_a.data();
        if (!shot_b_hwc3) shot_b_hwc3 = synth_b.data();
    }

    const size_t no = size_t(Ho) * size_t(Wo);
    const std::vector<float> master_in(master_hwc3, master_hwc3 + no * 3u);

    std::vector<float> removed_var, scratch, ker;
    auto prepare_removed_variance = [&]() {
        if(!pre_manifold_master_hwc3 || !removed_var.empty())return;
        std::vector<float> rem_sq;
        rem_sq.resize(no * 3u);
        removed_var.resize(no * 3u);
        for (size_t i = 0; i < no * 3u; ++i) {
            const float d = pre_manifold_master_hwc3[i] - master_in[i];
            rem_sq[i] = d * d;
        }
        detail::gauss_reflect<3>(
            rem_sq.data(), removed_var.data(), Ho, Wo, 6.0 * double(scale), scratch, ker, n_threads);
    };

    auto posterior_gauss=[&](const float* a,float* b,double sigma){
        detail::make_cv_gaussian_kernel(sigma,ker);
        int radius=int(ker.size()/2);
        detail::sep_symmetric_reflect<1>(a,b,Ho,Wo,ker.data(),radius,ker.data(),radius,scratch,n_threads);
    };
    const int rad_splat = 9 * scale;
    std::vector<float> field, norm, cert_map, delta, prop_sq, prop_var, pedestal;

    auto sparse_apply=[&](int ch,const auto& events,const auto& eligible,const auto& prepared,RbChannelPeakStats& cst){
        std::vector<size_t> selected;
        for(size_t i=0;i<prepared.size();i++)if(prepared[i].estimate>1.e-7){
            if(!(prepared[i].estimate<0x1p40))return false;
            selected.push_back(i);
        }
        if(selected.empty())return true;
        std::vector<float> pker,rker;detail::make_cv_gaussian_kernel(5.5,pker);detail::make_cv_gaussian_kernel(6.,rker);
        const int rp=int(pker.size()/2),rr=int(rker.size()/2),halo=std::max(rp,rr),pad=rad_splat+rp;
        struct Box{int x0,y0,x1,y1;std::vector<size_t> hits;};
        if(selected.size()>size_t(1)+no/size_t((2*pad+1)*(2*pad+1)*3))return false;
        std::vector<Box> boxes;
        for(size_t u:selected){const auto& ev=events[eligible[u]];int x=int(std::rint(ev.x0)),y=int(std::rint(ev.y0));
            Box b{std::max(0,x-pad),std::max(0,y-pad),std::min(Wo,x+pad+1),std::min(Ho,y+pad+1),{u}};
            for(size_t j=0;j<boxes.size();){const auto& t=boxes[j];
                if(b.x1<=t.x0||t.x1<=b.x0||b.y1<=t.y0||t.y1<=b.y0){++j;continue;}
                b.x0=std::min(b.x0,t.x0);b.x1=std::max(b.x1,t.x1);b.y0=std::min(b.y0,t.y0);b.y1=std::max(b.y1,t.y1);
                b.hits.insert(b.hits.end(),t.hits.begin(),t.hits.end());boxes.erase(boxes.begin()+ptrdiff_t(j));j=0;
            }
            boxes.push_back(std::move(b));
        }
        size_t area=0;for(const auto& b:boxes)area+=size_t(Wo)*(std::min(Ho,b.y1+halo)-std::max(0,b.y0-halo));
        if(area>=no)return false;
        // The frozen full add maps -0 + +0 to +0 outside the finite support.
        // Delegate any such master, or non-finite radiance, to the full route.
        for(size_t i=0;i<no;i++){const uint32_t u=std::bit_cast<uint32_t>(master_in[i*3+ch]);
            if(u==0x80000000u||(u&0x7fffffff)>=0x7f800000u)return false;
            if(pre_manifold_master_hwc3 && !(std::abs(pre_manifold_master_hwc3[i*3+ch]-master_in[i*3+ch])<0x1p60f))return false;
        }
        struct Row {int y,x;std::vector<float> v;};std::vector<Row> parts;
        for(auto& b:boxes){
            std::sort(b.hits.begin(),b.hits.end());
            // Retain the full row pitch, physical phase and the frozen SIMD
            // tail of both horizontal and vertical passes at this width.
            const int x0=0,y0=std::max(0,b.y0-halo),x1=Wo,y1=std::min(Ho,b.y1+halo);
            const int w=x1-x0,h=y1-y0;const size_t nn=size_t(w)*h;
            std::vector<float> data(nn),norm0(nn),cert(nn),sq0(nn),pv(nn),ped(nn),temp;
            for(size_t i:b.hits){
                const auto& ev=events[eligible[i]];const auto [estimate,zc,zt]=prepared[i];
                const float weight=float(detail::clamp_v((zc-(zt+.40))/1.10,0.,1.));
                const double rw=detail::kPeakRadii[size_t(detail::clamp_v(ev.kind_r,0,2))],iv=.5/(rw*rw);
                const int ix=int(std::rint(ev.x0)),iy=int(std::rint(ev.y0));
                for(int y=std::max(0,iy-rad_splat);y<std::min(Ho,iy+rad_splat+1);y++){
                    const double dy=double(float(y)-ev.y0);
                    for(int x=std::max(0,ix-rad_splat);x<std::min(Wo,ix+rad_splat+1);x++){
                        const double dx=double(float(x)-ev.x0);const float atom=float(std::exp(-(dx*dx+dy*dy)*iv));
                        size_t p=size_t(y-y0)*w+x-x0;data[p]+=float(double(ev.sign)*estimate)*atom;norm0[p]+=atom;
                        cert[p]=std::max(cert[p],weight*atom);
                    }
                }
            }
            for(size_t i=0;i<nn;i++){data[i]/=std::max(1.f,norm0[i]);sq0[i]=data[i]*data[i];}
            if(pre_manifold_master_hwc3){
                // Use the issued three-channel implementation for removed
                // variance so its CPU/Metal choice and arithmetic are preserved.
                // It can switch backend at runtime; for the eligible region,
                // obtain its exact cells through the shared full helper.
                prepare_removed_variance();
                detail::sep_symmetric_reflect<1>(sq0.data(),pv.data(),h,w,rker.data(),rr,rker.data(),rr,temp,n_threads);
                for(size_t i=0;i<nn;i++)if(data[i]!=0.f){
                    const float rem=removed_var[(size_t(y0)*Wo+i)*3+ch];
                    const float mix=std::sqrt(rem/(rem+pv[i]+1.e-12f)),cw=detail::clamp_v(cert[i],0.f,1.f);
                    data[i]*=cw+(1.f-cw)*mix;}
            }
            detail::sep_symmetric_reflect<1>(data.data(),ped.data(),h,w,pker.data(),rp,pker.data(),rp,temp,n_threads);
            for(int y=b.y0;y<b.y1;y++){
                Row row{y,b.x0,{}};row.v.resize(b.x1-b.x0);
                for(int x=b.x0;x<b.x1;x++){const size_t i=size_t(y-y0)*w+x-x0;row.v[x-b.x0]=data[i]-ped[i];}
                parts.push_back(std::move(row));
            }
        }
        std::sort(parts.begin(),parts.end(),[](const Row& a,const Row& b){return a.y==b.y?a.x<b.x:a.y<b.y;});
        double sq=0.,sum=0.;
        for(const auto& row:parts)for(size_t k=0;k<row.v.size();k++){
            const float z=row.v[k];master_hwc3[(size_t(row.y)*Wo+row.x+k)*3+ch]+=z;
            sq+=double(z)*double(z);sum+=double(z);
        }
        cst.accepted=selected.size();cst.rms_injected=std::sqrt(sq/double(no));cst.mean_drift=sum/double(no);
        return true;
    };

    raw_peaks::PairGuide pair;
    for (int ch : {0, 2}) {
        RbChannelPeakStats& cst = (ch == 0) ? stats.r : stats.b;
        const std::vector<RawPeakEvent> events = early ? std::move((*early)[ch/2]) : raw_peaks::search_twofold(
            shot_a_hwc3, shot_b_hwc3, valid_cov_1x, scale, master_in.data(), bank, ch, n_threads,&pair);
        cst.candidates = events.size();
        if (events.empty()) continue;
        cst.max_null_score = double(events[0].max_null_s);

        std::vector<size_t> eligible;
        for(size_t i=0;i<events.size();++i)if(!(events[i].score<4.35f))eligible.push_back(i);
        const size_t pass_score=eligible.size(),reg_a=eligible.size();
        struct Prepared {double estimate=0.,z_comb=0.,z_thr=0.;};
        std::vector<Prepared> prepared(eligible.size());
        std::atomic<size_t> b_calls{0};
        detail::parallel_rows(int(eligible.size()),n_threads,[&](int first,int last){
        size_t local_b=0;
        for(int i=first;i<last;++i){
            const auto& ev=events[eligible[i]];
            detail::HalfRegressionFit fit0{}, fit1{};
            detail::PkSaved memo[2];

            if (!detail::regress_raw_rb_half<false>(bank, 0, ch, master_in.data(), Ho, Wo, scale, ev.x0, ev.y0, ev.kind_r, fit0,double(ev.sign),nullptr,0.f,0.f,&memo[0])) continue;
            // A rejected first exposure group can never be rescued by the second one.
            const double sg = double(ev.sign);
            const double s_a0 = fit0.amp * sg;
            if(!(s_a0 > 0.0))continue;
            const double t0 = s_a0 / fit0.se;
            if(t0 < 2.70)continue;
            ++local_b;
            if (!detail::regress_raw_rb_half<false>(bank, 1, ch, master_in.data(), Ho, Wo, scale, ev.x0, ev.y0, ev.kind_r, fit1,double(ev.sign),&fit0,ev.score,ev.max_null_s,&memo[1])) continue;

            const double s_a1 = fit1.amp * sg;
            if (!(s_a1 > 0.0)) continue;
            const double t1 = s_a1 / fit1.se;
            const double var_sum = fit0.se * fit0.se + fit1.se * fit1.se;
            const double z_joint = (s_a0 + s_a1) / std::sqrt(var_sum);
            const double z_comb = 0.5 * (double(ev.score) + z_joint);
            const double z_thr = std::max(4.92, 1.06 * double(ev.max_null_s));

            if (std::min(t0, t1) < 2.70 || z_joint < 4.65 || z_comb < z_thr) continue;

            // Winner's-curse de-biasing: sign * sqrt(max(0, a_0 * a_1 - (se_0^2 + se_1^2)))
            const double a_prod_debiased = std::max(0.0, fit0.amp * fit1.amp - var_sum);
            if (!(a_prod_debiased > 0.0)) continue;
            const double a_mag = std::sqrt(a_prod_debiased);
            fit0.old_amp=detail::pk_prior_amplitude(memo[0],master_in.data(),Ho,Wo,scale,ch);
            if(!std::isfinite(fit0.old_amp))continue;
            fit1.old_amp=detail::pk_prior_amplitude(memo[1],master_in.data(),Ho,Wo,scale,ch);
            if(!std::isfinite(fit1.old_amp))continue;
            const double old_signed = std::max(0.0, 0.5 * (fit0.old_amp + fit1.old_amp) * sg);
            const double missing_mag = std::max(0.0, a_mag - old_signed);
            if (!(missing_mag > 1e-7)) continue;

            const double gate_z = detail::clamp_v((z_comb - z_thr) / 1.00, 0.0, 1.0);
            const double snr_rel = a_prod_debiased / (a_prod_debiased + var_sum + 1e-18);
            const double snr_gate = gate_z * snr_rel;
            const double estimate = double(ev.prob) * snr_gate * missing_mag;
            if (!(estimate > 1e-7)) continue;

            prepared[i]={estimate,z_comb,z_thr};
        }
        b_calls.fetch_add(local_b,std::memory_order_relaxed);
        },std::max(1,n_threads));
        const size_t reg_b=b_calls.load(std::memory_order_relaxed);
        if(scale==1 && sparse_apply(ch,events,eligible,prepared,cst)){
            std::fprintf(stderr,"[HQ-PeakWork] c=%d all=%zu score=%zu regressA=%zu regressB=%zu accepted=%zu null=%.9g sparse=1\n",
                ch,cst.candidates,pass_score,reg_a,reg_b,cst.accepted,cst.max_null_score);
            if(cst.accepted)stats.applied=true;
            continue;
        }
        for(size_t i=0;i<prepared.size();++i){
            if(!(prepared[i].estimate>1e-7))continue;
            const auto& ev=events[eligible[i]];
            const double sg=double(ev.sign);
            const auto [estimate,z_comb,z_thr]=prepared[i];
            if(cst.accepted==0) {
                // Reinitialize once per colour, before its FIRST original splat.
                field.assign(no,0.f);norm.assign(no,0.f);cert_map.assign(no,0.f);
            }
            const float cert_w = float(detail::clamp_v((z_comb - (z_thr + 0.40)) / 1.10, 0.0, 1.0));
            const double r_w = detail::kPeakRadii[size_t(detail::clamp_v(ev.kind_r, 0, 2))];
            const double inv2_rw2 = 0.5 / (r_w * r_w);

            const int ix = int(std::rint(ev.x0 * float(scale)));
            const int iy = int(std::rint(ev.y0 * float(scale)));
            const int py0 = std::max(-rad_splat, -iy);
            const int py1 = std::min(rad_splat, Ho - 1 - iy);
            const int px0 = std::max(-rad_splat, -ix);
            const int px1 = std::min(rad_splat, Wo - 1 - ix);
            const float inv_sc = 1.0f / float(scale);

            for (int py = py0; py <= py1; ++py) {
                const double dy = double(float(iy + py) * inv_sc - ev.y0);
                const size_t roff = size_t(iy + py) * size_t(Wo);
                for (int px = px0; px <= px1; ++px) {
                    const double dx = double(float(ix + px) * inv_sc - ev.x0);
                    const float atom = float(std::exp(-(dx * dx + dy * dy) * inv2_rw2));
                    const size_t pidx = roff + size_t(ix + px);
                    field[pidx] += float(sg * estimate) * atom;
                    norm[pidx] += atom;
                    cert_map[pidx] = std::max(cert_map[pidx], cert_w * atom);
                }
            }
            ++cst.accepted;
        }

        std::fprintf(stderr,"[HQ-PeakWork] c=%d all=%zu score=%zu regressA=%zu regressB=%zu accepted=%zu null=%.9g\n",
                     ch,cst.candidates,pass_score,reg_a,reg_b,cst.accepted,cst.max_null_score);
        if (cst.accepted == 0u) continue;
        prepare_removed_variance();
        delta.resize(no);pedestal.resize(no);
        if(!removed_var.empty()){prop_sq.resize(no);prop_var.resize(no);}

        for (size_t i = 0; i < no; ++i) {
            delta[i] = field[i] / std::max(1.0f, norm[i]);
        }

        // Enforce local removed-energy budget on uncertified marginal components while preserving certified stars
        if (!removed_var.empty()) {
            for (size_t i = 0; i < no; ++i) prop_sq[i] = delta[i] * delta[i];
            posterior_gauss(prop_sq.data(),prop_var.data(),6.0*double(scale));
            for (size_t i = 0; i < no; ++i) {
                const float rem = removed_var[i * 3u + size_t(ch)];
                const float mix = std::sqrt(rem / (rem + prop_var[i] + 1e-12f));
                const float cert = detail::clamp_v(cert_map[i], 0.0f, 1.0f);
                delta[i] *= (cert + (1.0f - cert) * mix);
            }
        }

        // Subtract wide symmetric BORDER_REFLECT Gaussian pedestal (5.5 * scale) for exact DC conservation
        posterior_gauss(delta.data(),pedestal.data(),5.5*double(scale));

        double sq_inj = 0.0, sum_inj = 0.0;
        for (size_t i = 0; i < no; ++i) {
            const float change = delta[i] - pedestal[i];
            master_hwc3[i * 3u + size_t(ch)] += change;
            sq_inj += double(change) * double(change);
            sum_inj += double(change);
        }
        cst.rms_injected = std::sqrt(sq_inj / double(no));
        cst.mean_drift = sum_inj / double(no);
        stats.applied = true;
    }

    return stats;
}

// 4-fold overload of restore_raw_rb_peaks
inline RawRbPeakStats restore_raw_rb_peaks_fourfold(
    float* master_hwc3, int Ho, int Wo, int scale,
    const float* folds_4_hwc3, const float* mass_4_hw,
    const RawRbSubgridBank& bank,
    const float* pre_manifold_master_hwc3 = nullptr,
    int n_threads = 1
) {
    if (!folds_4_hwc3 || bank.H1 <= 0 || bank.W1 <= 0) return {};
    const size_t n1 = size_t(bank.H1) * size_t(bank.W1);
    const size_t n1_3 = n1 * 3u;
    std::vector<float> shot_a(n1_3), shot_b(n1_3), min_cov(n1, 1.0f);

    const float* f0 = folds_4_hwc3 + 0u * n1_3;
    const float* f1 = folds_4_hwc3 + 1u * n1_3;
    const float* f2 = folds_4_hwc3 + 2u * n1_3;
    const float* f3 = folds_4_hwc3 + 3u * n1_3;

    for (size_t p = 0; p < n1; ++p) {
        float da = 2.0f, db = 2.0f;
        if (mass_4_hw) {
            const float m0 = mass_4_hw[0u * n1 + p];
            const float m1 = mass_4_hw[1u * n1 + p];
            const float m2 = mass_4_hw[2u * n1 + p];
            const float m3 = mass_4_hw[3u * n1 + p];
            da = std::max(1e-8f, m0 + m3);
            db = std::max(1e-8f, m1 + m2);
            min_cov[p] = std::min({m0, m1, m2, m3});
        }
        for (int c = 0; c < 3; ++c) {
            shot_a[p * 3u + c] = (f0[p * 3u + c] + f3[p * 3u + c]) / da;
            shot_b[p * 3u + c] = (f1[p * 3u + c] + f2[p * 3u + c]) / db;
        }
    }
    return restore_raw_rb_peaks(
        master_hwc3, Ho, Wo, scale, bank,
        shot_a.data(), shot_b.data(), min_cov.data(),
        pre_manifold_master_hwc3, n_threads);
}

// End-to-end turnkey helper for nj_1x_debayer.hpp (scale=1) and heraw_sr2x.cpp (scale=1 or 2)
struct HqCapturePlanes{
    RawRbSubgridBank bank;std::vector<float> shot_a,shot_b;
};
struct CapturePrep {
    std::shared_ptr<HqCapturePlanes> raw=std::make_shared<HqCapturePlanes>();
    std::future<std::array<std::vector<RawPeakEvent>,2>> search;
    std::array<std::vector<RawPeakEvent>,2> events;
    int reserved=0;
};
inline CapturePrep make_capture_prep(int Ho,int Wo,int scale,
    int sub_H1, int W1, int band_origin_y,
    const uint8_t (&cfa6x6)[6][6],
    const std::vector<std::vector<float>>& raw_frames,
    const std::vector<std::vector<float>>& flows_fy,
    const std::vector<std::vector<float>>& flows_fx,
    const std::vector<std::vector<float>>& mw_half,
    const std::vector<int>* use_indices = nullptr,
    const std::vector<uint8_t>* dup_exposure = nullptr,
    const std::vector<std::vector<uint8_t>>* raw_censored = nullptr,
    const float* sat_levels = nullptr,
    float default_sat = 0.985f,
    const std::vector<float>* frame_rel_weights = nullptr,
    const float lca_coeffs[4] = nullptr,
    const std::vector<float>* frame_ois_shifts = nullptr,
    float opt_cy_1x = 0.0f, float opt_cx_1x = 0.0f, float inv_opt_r_1x = 0.0f,
    float grid_offset_1x = 0.0f,
    int win_y0 = 0, int win_h = -1, int win_x0 = 0, int win_w = -1,
    int n_threads = 1,
    int search_threads = 0
) {
    CapturePrep result;
    auto& bank=result.raw->bank;auto& shot_a=result.raw->shot_a;auto& shot_b=result.raw->shot_b;
    bank = build_raw_rb_subgrid_bank(
        sub_H1, W1, band_origin_y, cfa6x6,
        raw_frames, flows_fy, flows_fx, mw_half,
        use_indices, dup_exposure, raw_censored,
        sat_levels, default_sat, frame_rel_weights,
        lca_coeffs, frame_ois_shifts,
        opt_cy_1x, opt_cx_1x, inv_opt_r_1x, grid_offset_1x,
        win_y0, win_h, win_x0, win_w, true, n_threads, true);

    if (bank.H1 < 24 || bank.W1 < 24 || Ho != bank.H1 * scale || Wo != bank.W1 * scale) return result;
    if (bank.fold_frame_counts[0] + bank.fold_frame_counts[1] < 6) return result;


    if(bank.slabbed) {
        detail::lattice_1x_from_rowlists(bank,0,bank.H1,bank.W1,.75,shot_a,n_threads);
        detail::lattice_1x_from_rowlists(bank,1,bank.H1,bank.W1,.75,shot_b,n_threads);
        for(auto& g:bank.green_rows){std::vector<RawRbSubgridBank::RawCell>().swap(g.cells);std::vector<size_t>().swap(g.offsets);}
    } else {
        synthesize_twofold_rgb_1x_from_bank(bank,shot_a,shot_b,n_threads);
        bank.pack_after_rgb(n_threads);
    }


    const int st = (search_threads > 0) ? search_threads : n_threads;
    result.reserved=st;
    result.search=std::async(std::launch::async,[hold=result.raw,scale,st,qclass=hqp::WorkerClass{}](){
        qclass.set();detail::MfRowTeam private_team;
        struct Scope{~Scope(){detail::hq40_local=nullptr;}} scope;detail::hq40_local=&private_team;
        std::array<std::vector<RawPeakEvent>,2> events;raw_peaks::PairGuide capture_pair;
        for(int ch:{0,2})events[ch/2]=raw_peaks::search_twofold(hold->shot_a.data(),hold->shot_b.data(),hold->bank.min_cov_1x.data(),
            scale,nullptr,hold->bank,ch,st,&capture_pair);
        return events;
    });
    return result;
}
inline HqManifoldCombinedStats run_hq_manifold_and_rb_peaks(
    float* master_hwc3, int Ho, int Wo, int scale,
    int sub_H1, int W1, int band_origin_y,
    const uint8_t (&cfa6x6)[6][6],
    const std::vector<std::vector<float>>& raw_frames,
    const std::vector<std::vector<float>>& flows_fy,
    const std::vector<std::vector<float>>& flows_fx,
    const std::vector<std::vector<float>>& mw_half,
    const std::vector<int>* use_indices = nullptr,
    const std::vector<uint8_t>* dup_exposure = nullptr,
    const std::vector<std::vector<uint8_t>>* raw_censored = nullptr,
    const float* sat_levels = nullptr,
    float default_sat = 0.985f,
    const std::vector<float>* frame_rel_weights = nullptr,
    const float lca_coeffs[4] = nullptr,
    const std::vector<float>* frame_ois_shifts = nullptr,
    float opt_cy_1x = 0.0f, float opt_cx_1x = 0.0f, float inv_opt_r_1x = 0.0f,
    float grid_offset_1x = 0.0f,
    int win_y0 = 0, int win_h = -1, int win_x0 = 0, int win_w = -1,
    int n_threads = 1, CapturePrep* prepared=nullptr
) {
    HqManifoldCombinedStats out{};
    if (!master_hwc3 || (scale != 1 && scale != 2)) return out;

    HqCapturePlanes local;HqCapturePlanes& use=prepared?*prepared->raw:local;
    auto& bank=use.bank;auto& shot_a=use.shot_a;auto& shot_b=use.shot_b;
    if(prepared){
        if(bank.H1<24 || bank.W1<24 || Ho!=bank.H1*scale || Wo!=bank.W1*scale ||
           bank.fold_frame_counts[0]+bank.fold_frame_counts[1]<6)return out;
    }else{
    bank = build_raw_rb_subgrid_bank(
        sub_H1, W1, band_origin_y, cfa6x6,
        raw_frames, flows_fy, flows_fx, mw_half,
        use_indices, dup_exposure, raw_censored,
        sat_levels, default_sat, frame_rel_weights,
        lca_coeffs, frame_ois_shifts,
        opt_cy_1x, opt_cx_1x, inv_opt_r_1x, grid_offset_1x,
        win_y0, win_h, win_x0, win_w, true, n_threads, true);

    if (bank.H1 < 24 || bank.W1 < 24 || Ho != bank.H1 * scale || Wo != bank.W1 * scale) return out;
    if (bank.fold_frame_counts[0] + bank.fold_frame_counts[1] < 6) return out;


    if(bank.slabbed) {
        detail::lattice_1x_from_rowlists(bank,0,bank.H1,bank.W1,.75,shot_a,n_threads);
        detail::lattice_1x_from_rowlists(bank,1,bank.H1,bank.W1,.75,shot_b,n_threads);
        for(auto& g:bank.green_rows){std::vector<RawRbSubgridBank::RawCell>().swap(g.cells);std::vector<size_t>().swap(g.offsets);}
    } else {
        synthesize_twofold_rgb_1x_from_bank(bank,shot_a,shot_b,n_threads);
        bank.pack_after_rgb(n_threads);
    }

    }
    const std::vector<float> pre_master(master_hwc3, master_hwc3 + size_t(Ho) * size_t(Wo) * 3u);
    out.manifold = projected_background_twofold(
        master_hwc3, Ho, Wo, scale,
        shot_a.data(), nullptr, shot_b.data(), nullptr,
        bank.H1, bank.W1, n_threads,pre_master.data());

    // At native scale, test the proposed chromatic removal at the actual
    // anchor CFA taps. The two smooth fold reconstructions have a different
    // sampling transfer from the native carrier, especially across focus.
    if (scale==1 && !use_indices && !raw_frames.empty()) {
        const nj_col::TextureWitness1x witness(sub_H1,W1,cfa6x6,raw_frames,flows_fy,flows_fx,dup_exposure);
        if(witness.n>=2){
            constexpr int B=16;
            const int ny=(Ho+B-1)/B,nx=(Wo+B-1)/B;
            std::vector<float> retain(size_t(ny)*nx);
            const float sat=sat_levels?sat_levels[0]:default_sat;
            detail::parallel_rows(ny,n_threads,[&](int lo,int hi){
                for(int by=lo;by<hi;++by)for(int bx=0;bx<nx;++bx){
                    const int y0=by*B,x0=bx*B;
                    const float supported=witness.at(win_y0+y0+B/2,win_x0+x0+B/2);
                    if(supported==0.f)continue;
                    double er=0.,dd=0.,err2=0.;
                    for(int y=y0;y<std::min(y0+B,Ho);++y)for(int x=x0;x<std::min(x0+B,Wo);++x){
                        const float v=raw_frames[0][size_t(y+win_y0)*W1+x+win_x0];
                        if(!(v>0.f&&v<sat))continue;
                        const int c=cfa6x6[(band_origin_y+win_y0+y)%6][(win_x0+x)%6];
                        const size_t i=(size_t(y)*Wo+x)*3;
                        const float* a=pre_master.data()+i,*b=master_hwc3+i;
                        const double dl=.25*((b[0]-a[0])+2.*(b[1]-a[1])+(b[2]-a[2]));
                        const double d=(b[c]-a[c])-dl,e=(v-a[c]-dl)*d;
                        dd+=d*d;er+=e;err2+=e*e;
                    }
                    if(dd>1e-20)retain[size_t(by)*nx+bx]=supported*float(1.-std::clamp((er+2.*std::sqrt(err2))/dd,0.,1.));
                }
            },1);
            detail::parallel_rows(Ho,n_threads,[&](int lo,int hi){
                for(int y=lo;y<hi;++y)for(int x=0;x<Wo;++x){
                    float wt;detail::bilerp_replicate_pixel<1>(retain.data(),ny,nx,(y+.5f)/B-.5f,(x+.5f)/B-.5f,&wt);
                    if(wt<=0.f)continue;
                    const size_t i=(size_t(y)*Wo+x)*3;
                    const float* a=pre_master.data()+i;float* b=master_hwc3+i;
                    const float dl=.25f*((b[0]-a[0])+2.f*(b[1]-a[1])+(b[2]-a[2]));
                    for(int c=0;c<3;++c)b[c]+=wt*(a[c]+dl-b[c]);
                }
            });
        }
    }
    if(prepared&&prepared->search.valid()){prepared->events=prepared->search.get();n_threads+=prepared->reserved;}
    out.peaks = restore_raw_rb_peaks(
        master_hwc3, Ho, Wo, scale, bank,
        shot_a.data(), shot_b.data(), bank.min_cov_1x.data(),
        pre_master.data(), n_threads,prepared?&prepared->events:nullptr);

    return out;
}

} // namespace heraw_hq_manifold
