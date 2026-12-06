#pragma once
#include "sub100_task_qos.hpp"
#include <bit>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#include "heraw_cfa_contract.hpp"
#include "nj_native_colour.hpp"

namespace heraw_photo_flux {

struct RestoreStats {
    size_t tiles = 0;
    size_t proposals = 0;
    size_t step1_fits = 0;
    size_t ridge_fits = 0;
    size_t colour_fits = 0;
    size_t changed_over_1dn = 0;
    size_t total_samples = 0;
    double rms_update = 0.0;
    double max_abs_mean_drift = 0.0;
    double elapsed_s = 0.0;
};

namespace detail {

constexpr double kPi = 3.14159265358979323846264338327950288;

template <typename T>
constexpr T clamp_v(T v, T lo, T hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

constexpr int kQ = 4;
constexpr int kStepWidths = 13;
constexpr int kStepShifts = 21;
constexpr int kStepAtoms = kStepWidths * kStepShifts; // 273
constexpr int kStepBins = 49;                         // [-6.0 .. +6.0] step 0.25
constexpr int kStepBinsPad = 52;                      // 4-double SIMD multiple

constexpr int kColSigmas = 11;
constexpr int kColMus = 17;
constexpr int kColAtoms = kColSigmas * kColMus;       // 187
constexpr int kColBins = 65;                          // [-8.0 .. +8.0] step 0.25
constexpr int kColBinsPad = 68;                       // 4-double SIMD multiple

inline double norm_cdf(double x) noexcept {
    constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;
    return 0.5 * std::erfc(-x * kInvSqrt2);
}

// Exact double-precision cos(z)^2 for |z| <= pi/2 (6 FMAs, error < 1.1e-16, zero libm call)
inline double cos2_half_pi_d(double z) noexcept {
    const double s = z * z;
    const double c = 1.0 - s * (0.5 - s * (4.1666666666666664e-2 - s * (1.3888888888888889e-3 -
                     s * (2.4801587301587302e-5 - s * (2.7557319223985893e-7 - s * 2.0876756987868099e-9)))));
    return c * c;
}

inline int idx_reflect_scipy(int i, int n) noexcept {
    if (n <= 1) return 0;
    if (i >= 0 && i < n) return i;
    const int period = 2 * n;
    int m = i % period;
    if (m < 0) m += period;
    return (m < n) ? m : (period - 1 - m);
}

inline int idx_reflect101_cv(int i, int n) noexcept {
    if (n <= 1) return 0;
    if (i >= 0 && i < n) return i;
    const int period = 2 * (n - 1);
    int m = i % period;
    if (m < 0) m += period;
    return (m < n) ? m : (period - m);
}

struct Dictionaries {
    double axis49[kStepBinsPad]{};
    double scales273[kStepAtoms]{};
    double centres273[kStepAtoms]{};
    double dic[kStepAtoms][kStepBinsPad]{};
    double dic2[kStepAtoms][kStepBinsPad]{};
    double ridge[kStepAtoms][kStepBinsPad]{};
    double ridge2[kStepAtoms][kStepBinsPad]{};

    double grid65[kColBinsPad]{};
    double mu187[kColAtoms]{};
    double sigma187[kColAtoms]{};
    double shapes[kColAtoms][kColBinsPad]{};
    double shapes2[kColAtoms][kColBinsPad]{};

    float lanczos_s1[4][8]{}; // Q=4, scale=1 -> step 0.25 (phases 0, 0.25, 0.5, 0.75)
    float lanczos_s2[2][8]{}; // Q=4, scale=2 -> step 0.50 (phases 0, 0.50)

    Dictionaries() noexcept {
        static constexpr double kWidths[kStepWidths] = {
            0.36, 0.44, 0.54, 0.66, 0.80, 0.98, 1.18, 1.42, 1.70, 2.03, 2.43, 2.90, 3.50
        };
        for (int b = 0; b < kStepBins; ++b) axis49[b] = -6.0 + 0.25 * double(b);
        for (int wi = 0; wi < kStepWidths; ++wi) {
            for (int si = 0; si < kStepShifts; ++si) {
                const int ix = wi * kStepShifts + si;
                const double w = kWidths[wi];
                const double c = -2.5 + 0.25 * double(si);
                scales273[ix] = w;
                centres273[ix] = c;
                for (int b = 0; b < kStepBins; ++b) {
                    const double u = (axis49[b] - c) / w;
                    const double d = norm_cdf(u);
                    const double r = std::exp(-0.5 * u * u);
                    dic[ix][b] = d;
                    dic2[ix][b] = d * d;
                    ridge[ix][b] = r;
                    ridge2[ix][b] = r * r;
                }
            }
        }

        static constexpr double kColSigList[kColSigmas] = {
            0.38, 0.50, 0.65, 0.82, 1.00, 1.25, 1.53, 1.90, 2.30, 2.80, 3.40
        };
        for (int b = 0; b < kColBins; ++b) grid65[b] = -8.0 + 0.25 * double(b);
        // np.meshgrid(mu_17, sigma_11) uses default indexing="xy": outer=sigma (11), inner=mu (17)
        for (int si = 0; si < kColSigmas; ++si) {
            for (int mi = 0; mi < kColMus; ++mi) {
                const int ix = si * kColMus + mi;
                const double mu = -2.0 + 0.25 * double(mi);
                const double sg = kColSigList[si];
                mu187[ix] = mu;
                sigma187[ix] = sg;
                for (int b = 0; b < kColBins; ++b) {
                    const double s = norm_cdf((grid65[b] - mu) / sg);
                    shapes[ix][b] = s;
                    shapes2[ix][b] = s * s;
                }
            }
        }

        auto fill_lanczos = [](double frac, float out[8]) noexcept {
            if (frac <= 1e-12) {
                for (int k = 0; k < 8; ++k) out[k] = (k == 3) ? 1.0f : 0.0f;
                return;
            }
            double sum = 0.0;
            double w[8]{};
            for (int k = 0; k < 8; ++k) {
                const double d = frac - double(k - 3);
                if (std::fabs(d) < 1e-12) {
                    w[k] = 1.0;
                } else if (std::fabs(d) >= 4.0) {
                    w[k] = 0.0;
                } else {
                    const double pd = kPi * d;
                    const double pd4 = 0.25 * pd;
                    w[k] = (std::sin(pd) * std::sin(pd4)) / (pd * pd4);
                }
                sum += w[k];
            }
            const double inv = 1.0 / sum;
            for (int k = 0; k < 8; ++k) out[k] = float(w[k] * inv);
        };
        for (int p = 0; p < 4; ++p) fill_lanczos(0.25 * double(p), lanczos_s1[p]);
        for (int p = 0; p < 2; ++p) fill_lanczos(0.50 * double(p), lanczos_s2[p]);
    }
};

inline const Dictionaries& dicts() noexcept {
    static const Dictionaries d{};
    return d;
}

// Separable 2D Gaussian filter on HWC3 float array with scipy mode="reflect" (d c b a | a b c d)
inline void gaussian_filter_hwc3_reflect(
    const float* src, float* dst, int H, int W, double sigma, double truncate,
    std::vector<float>& tmp_buf, std::vector<float>& ker_buf
) {
    const size_t n3 = size_t(H) * size_t(W) * 3u;
    if (sigma <= 1e-6 || H <= 0 || W <= 0) {
        if (src != dst) std::memcpy(dst, src, n3 * sizeof(float));
        return;
    }
    const int rad = int(truncate * sigma + 0.5);
    if (rad <= 0) {
        if (src != dst) std::memcpy(dst, src, n3 * sizeof(float));
        return;
    }
    const int klen = 2 * rad + 1;
    ker_buf.resize(size_t(klen));
    double ksum = 0.0;
    for (int k = -rad; k <= rad; ++k) {
        const double w = std::exp(-0.5 * (double(k) / sigma) * (double(k) / sigma));
        ker_buf[size_t(k + rad)] = float(w);
        ksum += w;
    }
    const float inv_ksum = float(1.0 / ksum);
    for (int k = 0; k < klen; ++k) ker_buf[size_t(k)] *= inv_ksum;

    tmp_buf.resize(n3);
    const float* __restrict kw = ker_buf.data();

#if defined(__aarch64__)
    if((rad==4 || rad==10 || rad==13) && W>=2*rad+4){
        #pragma clang fp contract(off)
        const int n=W*3;
        for(int y=0;y<H;y++){
            const float *row=src+size_t(y)*n;float *d=tmp_buf.data()+size_t(y)*n;
            for(int x=0;x<rad;x++)for(int z:{x,W-1-x})for(int c=0;c<3;c++){
                float v=0;for(int k=-rad;k<=rad;k++)v=std::fma(kw[k+rad],row[3*idx_reflect_scipy(z+k,W)+c],v);d[3*z+c]=v;
            }
            int i=3*rad,stop=n-i;
            for(;i+16<=stop;i+=16){
                float32x4_t a[4];for(int j=0;j<4;j++)a[j]=vmulq_n_f32(vld1q_f32(row+i+4*j),kw[rad]);
                for(int k=1;k<=rad;k++){
                    const auto *m=row+i-3*k,*p=row+i+3*k;const float wk=kw[rad+k];
                    for(int j=0;j<4;j++){
                        auto v=vaddq_f32(vld1q_f32(m+4*j),vld1q_f32(p+4*j));
                        a[j]=rad==4 || k>8 ? vfmaq_n_f32(a[j],v,wk):vaddq_f32(a[j],vmulq_n_f32(v,wk));
                    }
                }
                for(int j=0;j<4;j++)vst1q_f32(d+i+4*j,a[j]);
            }
            for(;i<stop;i++){
                float v=kw[rad]*row[i];for(int k=1;k<=rad;k++){float z=row[i-3*k]+row[i+3*k];
                    v=rad==4||k>8?std::fma(kw[rad+k],z,v):v+(kw[rad+k]*z);}d[i]=v;
            }
        }
        for(int y=0;y<H;y++){
            const float *ctr=tmp_buf.data()+size_t(y)*n;float *d=dst+size_t(y)*n;
            const float *lo[256],*hi[256];
            for(int k=1;k<=rad;k++){
                lo[k]=tmp_buf.data()+size_t(idx_reflect_scipy(y-k,H))*n;hi[k]=tmp_buf.data()+size_t(idx_reflect_scipy(y+k,H))*n;
            }
            int i=0;
            for(;i+16<=n;i+=16){
                float32x4_t a[4];for(int j=0;j<4;j++)a[j]=vmulq_n_f32(vld1q_f32(ctr+i+j*4),kw[rad]);
                for(int k=1;k<=rad;k++)for(int j=0;j<4;j++)a[j]=vfmaq_n_f32(a[j],
                       vaddq_f32(vld1q_f32(lo[k]+i+j*4),vld1q_f32(hi[k]+i+j*4)),kw[rad+k]);
                for(int j=0;j<4;j++)vst1q_f32(d+i+4*j,a[j]);
            }
            for(;i<n;i++){float v=kw[rad]*ctr[i];for(int k=1;k<=rad;k++)v=std::fma(kw[rad+k],lo[k][i]+hi[k][i],v);d[i]=v;}
        }
        return;
    }
#endif

    // Horizontal pass
    for (int y = 0; y < H; ++y) {
        const float* __restrict srow = src + size_t(y) * size_t(W) * 3u;
        float* __restrict drow = tmp_buf.data() + size_t(y) * size_t(W) * 3u;
        const int x_in0 = std::min(W, rad);
        const int x_in1 = std::max(x_in0, W - rad);
        for (int x = 0; x < x_in0; ++x) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            for (int k = -rad; k <= rad; ++k) {
                const float w = kw[k + rad];
                const float* p = srow + size_t(idx_reflect_scipy(x + k, W)) * 3u;
                a0 += w * p[0]; a1 += w * p[1]; a2 += w * p[2];
            }
            drow[x * 3 + 0] = a0; drow[x * 3 + 1] = a1; drow[x * 3 + 2] = a2;
        }
        for (int x = x_in0; x < x_in1; ++x) {
            float a0 = kw[rad] * srow[x * 3 + 0];
            float a1 = kw[rad] * srow[x * 3 + 1];
            float a2 = kw[rad] * srow[x * 3 + 2];
            for (int k = 1; k <= rad; ++k) {
                const float w = kw[rad + k];
                const float* pm = srow + size_t(x - k) * 3u;
                const float* pp = srow + size_t(x + k) * 3u;
                a0 += w * (pm[0] + pp[0]);
                a1 += w * (pm[1] + pp[1]);
                a2 += w * (pm[2] + pp[2]);
            }
            drow[x * 3 + 0] = a0; drow[x * 3 + 1] = a1; drow[x * 3 + 2] = a2;
        }
        for (int x = x_in1; x < W; ++x) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            for (int k = -rad; k <= rad; ++k) {
                const float w = kw[k + rad];
                const float* p = srow + size_t(idx_reflect_scipy(x + k, W)) * 3u;
                a0 += w * p[0]; a1 += w * p[1]; a2 += w * p[2];
            }
            drow[x * 3 + 0] = a0; drow[x * 3 + 1] = a1; drow[x * 3 + 2] = a2;
        }
    }

    // Vertical pass (blocked in 256-float L1 chunks for wide-sigma cache locality)
    const size_t stride = size_t(W) * 3u;
    for (int y = 0; y < H; ++y) {
        float* __restrict drow = dst + size_t(y) * stride;
        const float w0 = kw[rad];
        const float* __restrict r_cen = tmp_buf.data() + size_t(y) * stride;
        for (size_t i0 = 0; i0 < stride; i0 += 256u) {
            const size_t ie = std::min(stride, i0 + 256u);
            for (size_t i = i0; i < ie; ++i) drow[i] = w0 * r_cen[i];
            for (int k = 1; k <= rad; ++k) {
                const float w = kw[rad + k];
                const float* __restrict rm = tmp_buf.data() + size_t(idx_reflect_scipy(y - k, H)) * stride;
                const float* __restrict rp = tmp_buf.data() + size_t(idx_reflect_scipy(y + k, H)) * stride;
                for (size_t i = i0; i < ie; ++i) {
                    drow[i] += w * (rm[i] + rp[i]);
                }
            }
        }
    }
}

// Separable 2D Gaussian filter on scalar HW float array with scipy mode="reflect"
inline void gaussian_filter_hw1_reflect(
    const float* src, float* dst, int H, int W, double sigma, double truncate,
    std::vector<float>& tmp_buf, std::vector<float>& ker_buf
) {
    const size_t n = size_t(H) * size_t(W);
    const int rad = int(truncate * sigma + 0.5);
    if (rad <= 0 || H <= 0 || W <= 0) {
        if (src != dst) std::memcpy(dst, src, n * sizeof(float));
        return;
    }
    const int klen = 2 * rad + 1;
    ker_buf.resize(size_t(klen));
    double ksum = 0.0;
    for (int k = -rad; k <= rad; ++k) {
        const double w = std::exp(-0.5 * (double(k) / sigma) * (double(k) / sigma));
        ker_buf[size_t(k + rad)] = float(w);
        ksum += w;
    }
    const float inv_ksum = float(1.0 / ksum);
    for (int k = 0; k < klen; ++k) ker_buf[size_t(k)] *= inv_ksum;

    tmp_buf.resize(n);
    const float* __restrict kw = ker_buf.data();
    for (int y = 0; y < H; ++y) {
        const float* __restrict srow = src + size_t(y) * size_t(W);
        float* __restrict drow = tmp_buf.data() + size_t(y) * size_t(W);
        const int x_in0 = std::min(W, rad);
        const int x_in1 = std::max(x_in0, W - rad);
        for (int x = 0; x < x_in0; ++x) {
            float acc = 0.0f;
            for (int k = -rad; k <= rad; ++k) acc += kw[k + rad] * srow[idx_reflect_scipy(x + k, W)];
            drow[x] = acc;
        }
        for (int x = x_in0; x < x_in1; ++x) {
            float acc = kw[rad] * srow[x];
            for (int k = 1; k <= rad; ++k) acc += kw[rad + k] * (srow[x - k] + srow[x + k]);
            drow[x] = acc;
        }
        for (int x = x_in1; x < W; ++x) {
            float acc = 0.0f;
            for (int k = -rad; k <= rad; ++k) acc += kw[k + rad] * srow[idx_reflect_scipy(x + k, W)];
            drow[x] = acc;
        }
    }
    for (int y = 0; y < H; ++y) {
        float* __restrict drow = dst + size_t(y) * size_t(W);
        const float w0 = kw[rad];
        const float* __restrict r0 = tmp_buf.data() + size_t(y) * size_t(W);
        for (int x = 0; x < W; ++x) drow[x] = w0 * r0[x];
        for (int k = 1; k <= rad; ++k) {
            const float w = kw[rad + k];
            const float* __restrict rm = tmp_buf.data() + size_t(idx_reflect_scipy(y - k, H)) * size_t(W);
            const float* __restrict rp = tmp_buf.data() + size_t(idx_reflect_scipy(y + k, H)) * size_t(W);
            for (int x = 0; x < W; ++x) drow[x] += w * (rm[x] + rp[x]);
        }
    }
}

struct FFG { float id,x,y,vx,vy,xy,det; };
struct FFCompactBank { int h=0,w=0;std::vector<float>m,z;std::vector<FFG> geo;double gs=0.; };
struct LatticeScratch {
    FFCompactBank ff_bank[3];const float* ff_id[3]{};bool ff_compact=false;
    std::vector<FFG> dense_geo[3];const float* dense_key[3]{}; double dense_sig[3]{-1.,-1.,-1.};
    std::vector<float> kg, kt, ku;
    std::vector<float> h_mg, h_mt, h_mu, h_zg, h_zt;
    std::vector<float> v_acc;
};

// Native-only Q4 support. Preserve the original relative Q4 tap order,
// including paired sums for interiors and reflect101's shifted right/bottom phase.
inline void ff_lattice(FFCompactBank& b,const float* z,double sigma,bool linear,float* out,LatticeScratch &sc){
    const int W=b.w,H=b.h,rad=int(std::ceil(14*sigma)),wq=4*W,hq=4*H;
    const size_t stride=size_t(W)*3,n=size_t(H)*stride;
    if(linear && b.geo.size()==n && b.gs==sigma){
        const auto *kg=sc.kg.data(),*kt=sc.kt.data();sc.h_zg.resize(n);sc.h_zt.resize(n);
    if(linear && rad==11 && W>=9){
        constexpr bool mass=false;
        for(int y=0;y<H;y++){
            const size_t base=size_t(y)*stride;
            const float *zz=z+base,*mm=b.m.data()+base;
            // Border reflect101 on the Q4 grid has a different far-right
            // phase; keep its original ordered negative-to-positive taps.
            auto edge=[&](int x){
                for(int c=0;c<3;c++){
                    float mg=0,mu=0,mt=0,zg=0,zt=0;
                    for(int k=-11;k<=11;k++){int j=idx_reflect101_cv(4*x+k,4*W);if(j&3)continue;
                        size_t i=(j/4)*3+c;zg=std::fma(kg[11+k],zz[i],zg);zt=std::fma(kt[11+k],zz[i],zt);
                        if constexpr(mass){mg=std::fma(kg[11+k],mm[i],mg);mt=std::fma(kt[11+k],mm[i],mt);
                            mu=std::fma(sc.ku[11+k],mm[i],mu);}
                    }
                    size_t o=base+3*x+c;sc.h_zg[o]=zg;sc.h_zt[o]=zt;
                    if constexpr(mass){sc.h_mg[o]=mg;sc.h_mt[o]=mt;sc.h_mu[o]=mu;}
                }
            };
            for(int x=0;x<3;x++)edge(x);
            for(int x=W-2;x<W;x++)edge(x);
            int i=9,stop=3*(W-2);
#if defined(__aarch64__) && defined(__ARM_NEON)
            for(;i+4<=stop;i+=4){
                float32x4_t zg=vmulq_n_f32(vld1q_f32(zz+i),kg[11]),zt{},mg{},mt{},mu{};
                if constexpr(mass)mg=vmulq_n_f32(vld1q_f32(mm+i),kg[11]);
                for(int k=1;k<=2;k++){
                    auto l=vld1q_f32(zz+i-3*k),r=vld1q_f32(zz+i+3*k);
                    zg=vfmaq_n_f32(zg,vaddq_f32(r,l),kg[11+4*k]);zt=vfmaq_n_f32(zt,vsubq_f32(r,l),kt[11+4*k]);
                    if constexpr(mass){
                        auto ml=vld1q_f32(mm+i-3*k),mr=vld1q_f32(mm+i+3*k),ms=vaddq_f32(mr,ml);
                        mg=vfmaq_n_f32(mg,ms,kg[11+4*k]);mu=vfmaq_n_f32(mu,ms,sc.ku[11+4*k]);
                        mt=vfmaq_n_f32(mt,vsubq_f32(mr,ml),kt[11+4*k]);
                    }
                }
                vst1q_f32(sc.h_zg.data()+base+i,zg);vst1q_f32(sc.h_zt.data()+base+i,zt);
                if constexpr(mass){vst1q_f32(sc.h_mg.data()+base+i,mg);vst1q_f32(sc.h_mu.data()+base+i,mu);
                                   vst1q_f32(sc.h_mt.data()+base+i,mt);}
            }
#endif
            for(;i<stop;i++){
                float zg=kg[11]*zz[i],zt=0,mg=0,mt=0,mu=0;
                if constexpr(mass)mg=kg[11]*mm[i];
                for(int k=1;k<=2;k++){
                    zg=std::fma(kg[11+4*k],zz[i+3*k]+zz[i-3*k],zg);zt=std::fma(kt[11+4*k],zz[i+3*k]-zz[i-3*k],zt);
                    if constexpr(mass){float ms=mm[i+3*k]+mm[i-3*k];mg=std::fma(kg[11+4*k],ms,mg);
                        mu=std::fma(sc.ku[11+4*k],ms,mu);mt=std::fma(kt[11+4*k],mm[i+3*k]-mm[i-3*k],mt);}
                }
                sc.h_zg[base+i]=zg;sc.h_zt[base+i]=zt;
                if constexpr(mass){sc.h_mg[base+i]=mg;sc.h_mt[base+i]=mt;sc.h_mu[base+i]=mu;}
            }
        }
    }

        else for(int y=0;y<H;y++)for(int x=0;x<W;x++){
            const int xq=4*x;const float *row=z+size_t(y)*stride;
            for(int c=0;c<3;c++){
                float zg=0,zt=0;
                if(xq>=rad&&xq+rad<wq){
                    zg=kg[rad]*row[x*3+c];
                    for(int k=4;k<=rad;k+=4){
                        float a=row[(x-k/4)*3+c],d=row[(x+k/4)*3+c];
                        zg+=kg[rad+k]*(d+a);zt+=kt[rad+k]*(d-a);
                    }
                }else for(int k=-rad;k<=rad;k++){
                    const int i=idx_reflect101_cv(xq+k,wq);
                    if(!(i&3)){float v=row[(i/4)*3+c];zg+=kg[rad+k]*v;zt+=kt[rad+k]*v;}
                }
                size_t o=size_t(y)*stride+3*x+c;sc.h_zg[o]=zg;sc.h_zt[o]=zt;
            }
        }
        sc.v_acc.resize(3*stride);
        for(int y=0;y<H;y++){
            const size_t base=size_t(y)*stride;
            float *v=sc.v_acc.data(),*tx=v+stride,*ty=tx+stride;
            for(size_t i=0;i<stride;i++){v[i]=kg[rad]*sc.h_zg[base+i];tx[i]=kg[rad]*sc.h_zt[base+i];ty[i]=0.f;}
            for(int k=1;k<=rad;k++){
                int a=idx_reflect101_cv(y*4-k,hq),d=idx_reflect101_cv(y*4+k,hq);
                if((a&3)&&(d&3))continue;
                if(!(a&3)&&!(d&3)){
                    const size_t i0=size_t(a/4)*stride,i1=size_t(d/4)*stride;
                    for(size_t i=0;i<stride;i++){
                        float za=sc.h_zg[i0+i],zd=sc.h_zg[i1+i];
                        v[i]+=kg[rad+k]*(zd+za);tx[i]+=kg[rad+k]*(sc.h_zt[i1+i]+sc.h_zt[i0+i]);ty[i]+=kt[rad+k]*(zd-za);
                    }
                }else{
                    const bool pos=(a&3);const size_t j=size_t((pos?d:a)/4)*stride;
                    for(size_t i=0;i<stride;i++){
                        const float za=pos?0.f:sc.h_zg[j+i],zd=pos?sc.h_zg[j+i]:0.f;
                        v[i]+=kg[rad+k]*(zd+za);tx[i]+=kg[rad+k]*(sc.h_zt[j+i]+0.f);ty[i]+=kt[rad+k]*(zd-za);
                    }
                }
            }
            for(size_t i=0;i<stride;i++){
                size_t o=base+i;const auto &g=b.geo[o];const float mean=v[i]*g.id;
                if(g.det>0.f){
                    const float cx=tx[i]*g.id-mean*g.x,cy=ty[i]*g.id-mean*g.y;
                    out[o]=mean-(g.x*(g.vy*cx-g.xy*cy)+g.y*(g.vx*cy-g.xy*cx))/g.det;
                }else out[o]=mean;
            }
        }
        return;
    }
    if(linear){b.geo.resize(n);b.gs=sigma;}

    const auto *m=b.m.data(); const auto *kg=sc.kg.data(),*kt=sc.kt.data(),*ku=sc.ku.data();
    sc.h_mg.resize(n);sc.h_zg.resize(n);
    if(linear){sc.h_mt.resize(n);sc.h_mu.resize(n);sc.h_zt.resize(n);}
    if(linear && rad==11 && W>=9){
        constexpr bool mass=true;
        for(int y=0;y<H;y++){
            const size_t base=size_t(y)*stride;
            const float *zz=z+base,*mm=b.m.data()+base;
            // Border reflect101 on the Q4 grid has a different far-right
            // phase; keep its original ordered negative-to-positive taps.
            auto edge=[&](int x){
                for(int c=0;c<3;c++){
                    float mg=0,mu=0,mt=0,zg=0,zt=0;
                    for(int k=-11;k<=11;k++){int j=idx_reflect101_cv(4*x+k,4*W);if(j&3)continue;
                        size_t i=(j/4)*3+c;zg=std::fma(kg[11+k],zz[i],zg);zt=std::fma(kt[11+k],zz[i],zt);
                        if constexpr(mass){mg=std::fma(kg[11+k],mm[i],mg);mt=std::fma(kt[11+k],mm[i],mt);
                            mu=std::fma(sc.ku[11+k],mm[i],mu);}
                    }
                    size_t o=base+3*x+c;sc.h_zg[o]=zg;sc.h_zt[o]=zt;
                    if constexpr(mass){sc.h_mg[o]=mg;sc.h_mt[o]=mt;sc.h_mu[o]=mu;}
                }
            };
            for(int x=0;x<3;x++)edge(x);
            for(int x=W-2;x<W;x++)edge(x);
            int i=9,stop=3*(W-2);
#if defined(__aarch64__) && defined(__ARM_NEON)
            for(;i+4<=stop;i+=4){
                float32x4_t zg=vmulq_n_f32(vld1q_f32(zz+i),kg[11]),zt{},mg{},mt{},mu{};
                if constexpr(mass)mg=vmulq_n_f32(vld1q_f32(mm+i),kg[11]);
                for(int k=1;k<=2;k++){
                    auto l=vld1q_f32(zz+i-3*k),r=vld1q_f32(zz+i+3*k);
                    zg=vfmaq_n_f32(zg,vaddq_f32(r,l),kg[11+4*k]);zt=vfmaq_n_f32(zt,vsubq_f32(r,l),kt[11+4*k]);
                    if constexpr(mass){
                        auto ml=vld1q_f32(mm+i-3*k),mr=vld1q_f32(mm+i+3*k),ms=vaddq_f32(mr,ml);
                        mg=vfmaq_n_f32(mg,ms,kg[11+4*k]);mu=vfmaq_n_f32(mu,ms,sc.ku[11+4*k]);
                        mt=vfmaq_n_f32(mt,vsubq_f32(mr,ml),kt[11+4*k]);
                    }
                }
                vst1q_f32(sc.h_zg.data()+base+i,zg);vst1q_f32(sc.h_zt.data()+base+i,zt);
                if constexpr(mass){vst1q_f32(sc.h_mg.data()+base+i,mg);vst1q_f32(sc.h_mu.data()+base+i,mu);
                                   vst1q_f32(sc.h_mt.data()+base+i,mt);}
            }
#endif
            for(;i<stop;i++){
                float zg=kg[11]*zz[i],zt=0,mg=0,mt=0,mu=0;
                if constexpr(mass)mg=kg[11]*mm[i];
                for(int k=1;k<=2;k++){
                    zg=std::fma(kg[11+4*k],zz[i+3*k]+zz[i-3*k],zg);zt=std::fma(kt[11+4*k],zz[i+3*k]-zz[i-3*k],zt);
                    if constexpr(mass){float ms=mm[i+3*k]+mm[i-3*k];mg=std::fma(kg[11+4*k],ms,mg);
                        mu=std::fma(sc.ku[11+4*k],ms,mu);mt=std::fma(kt[11+4*k],mm[i+3*k]-mm[i-3*k],mt);}
                }
                sc.h_zg[base+i]=zg;sc.h_zt[base+i]=zt;
                if constexpr(mass){sc.h_mg[base+i]=mg;sc.h_mt[base+i]=mt;sc.h_mu[base+i]=mu;}
            }
        }
    }

    else for(int y=0;y<H;y++){
        const auto *mr=m+size_t(y)*stride,*zr=z+size_t(y)*stride;
        for(int x=0;x<W;x++){
            const int xq=x*4;size_t o=size_t(y)*stride+3*x;
            for(int c=0;c<3;c++){
                float mg=0,zg=0,mt=0,mu=0,zt=0;
                if(xq>=rad&&xq+rad<wq){
                    mg=kg[rad]*mr[x*3+c];zg=kg[rad]*zr[x*3+c];
                    for(int k=4;k<=rad;k+=4){
                        size_t a=size_t(x-k/4)*3+c,d=size_t(x+k/4)*3+c;
                        const float ms=mr[d]+mr[a],zs=zr[d]+zr[a];
                        mg+=kg[rad+k]*ms;zg+=kg[rad+k]*zs;
                        if(linear){mt+=kt[rad+k]*(mr[d]-mr[a]);mu+=ku[rad+k]*ms;zt+=kt[rad+k]*(zr[d]-zr[a]);}
                    }
                }else{
                    for(int k=-rad;k<=rad;k++){
                        const int ix=idx_reflect101_cv(xq+k,wq);if(ix&3)continue;size_t i=size_t(ix/4)*3+c;
                        mg+=kg[rad+k]*mr[i];zg+=kg[rad+k]*zr[i];
                        if(linear){mt+=kt[rad+k]*mr[i];mu+=ku[rad+k]*mr[i];zt+=kt[rad+k]*zr[i];}
                    }
                }
                sc.h_mg[o+c]=mg;sc.h_zg[o+c]=zg;
                if(linear){sc.h_mt[o+c]=mt;sc.h_mu[o+c]=mu;sc.h_zt[o+c]=zt;}
            }
        }
    }
    const float reg=float(.035*sigma*sigma);
    for(int y=0;y<H;y++){
        struct T{int lo,hi;float g,t,u;};T taps[64];int nt=0;
        for(int k=1;k<=rad;k++){
            int a=idx_reflect101_cv(4*y-k,hq),d=idx_reflect101_cv(4*y+k,hq);
            if((a&3)&&(d&3))continue;
            taps[nt++]={(a&3)?-1:a/4,(d&3)?-1:d/4,kg[rad+k],kt[rad+k],ku[rad+k]};
        }
        size_t f2i=0;
#if defined(__aarch64__)
        if(linear && y*4>=rad && y*4+rad<hq && nt==2){
            for(;f2i+4<=stride;f2i+=4){
                size_t o=size_t(y)*stride+f2i;auto ld=[&](auto &a,size_t j){return vld1q_f32(a.data()+j);};
                float32x4_t ms=vmulq_n_f32(ld(sc.h_mg,o),kg[rad]),vs=vmulq_n_f32(ld(sc.h_zg,o),kg[rad]),
                  mx=vmulq_n_f32(ld(sc.h_mt,o),kg[rad]),my{},tx=vmulq_n_f32(ld(sc.h_zt,o),kg[rad]),
                  ty{},mug=vmulq_n_f32(ld(sc.h_mu,o),kg[rad]),mgu{},mtt{};
                for(int k=1;k<=2;k++){
                    auto rm=o-k*stride,rp=o+k*stride;
                    auto mgm=ld(sc.h_mg,rm),mgp=ld(sc.h_mg,rp),zgm=ld(sc.h_zg,rm),zgp=ld(sc.h_zg,rp);
                    auto pt=ld(sc.h_mt,rp),mt=ld(sc.h_mt,rm),mg=vaddq_f32(mgp,mgm);
                    float g=kg[rad+4*k],t=kt[rad+4*k],u=ku[rad+4*k];
                    ms=vfmaq_n_f32(ms,mg,g);vs=vfmaq_n_f32(vs,vaddq_f32(zgp,zgm),g);
                    mx=vfmaq_n_f32(mx,vaddq_f32(pt,mt),g);my=vfmaq_n_f32(my,vsubq_f32(mgp,mgm),t);
                    tx=vfmaq_n_f32(tx,vaddq_f32(ld(sc.h_zt,rp),ld(sc.h_zt,rm)),g);ty=vfmaq_n_f32(ty,vsubq_f32(zgp,zgm),t);
                    mug=vfmaq_n_f32(mug,vaddq_f32(ld(sc.h_mu,rp),ld(sc.h_mu,rm)),g);
                    mgu=vfmaq_n_f32(mgu,mg,u);mtt=vfmaq_n_f32(mtt,vsubq_f32(pt,mt),t);
                }
                float ss[4],vv[4],ax[4],ay[4],vx0[4],vy0[4],vg[4],gu[4],tt[4];
                vst1q_f32(ss,ms);vst1q_f32(vv,vs);vst1q_f32(ax,mx);vst1q_f32(ay,my);
                vst1q_f32(vx0,tx);vst1q_f32(vy0,ty);vst1q_f32(vg,mug);vst1q_f32(gu,mgu);vst1q_f32(tt,mtt);
                for(int j=0;j<4;j++){
                    const float id=1.f/std::max(1e-8f,ss[j]),mean=vv[j]*id;
                    if(ss[j]>.025f){
                        const float x=ax[j]*id,yy=ay[j]*id,cx=vx0[j]*id-mean*x,cy=vy0[j]*id-mean*yy;
                        const float vx=vg[j]*id-x*x+reg,vy=gu[j]*id-yy*yy+reg,xy=tt[j]*id-x*yy;
                        const float det=std::max(1e-10f,vx*vy-xy*xy);
                        b.geo[o+j]={id,x,yy,vx,vy,xy,det};out[o+j]=mean-(x*(vy*cx-xy*cy)+yy*(vx*cy-xy*cx))/det;
                    }else{b.geo[o+j]={id,0,0,0,0,0,0};out[o+j]=mean;}
                }
            }
        }
#endif

        for(size_t i=f2i;i<stride;i++){
            const size_t o=size_t(y)*stride+i;const float g=kg[rad];
            float s=g*sc.h_mg[o],v=g*sc.h_zg[o],mx=0,my=0,ztx=0,zty=0,mug=0,mgu=0,mtt=0;
            if(linear){mx=g*sc.h_mt[o];ztx=g*sc.h_zt[o];mug=g*sc.h_mu[o];}
            for(int j=0;j<nt;j++){
                const auto &k=taps[j];auto get=[&](const auto &a,int r){return r<0?0.f:a[size_t(r)*stride+i];};
                const float p=get(sc.h_mg,k.hi),m=get(sc.h_mg,k.lo),pz=get(sc.h_zg,k.hi),mz=get(sc.h_zg,k.lo);
                s+=k.g*(p+m);v+=k.g*(pz+mz);
                if(linear){
                    const float pt=get(sc.h_mt,k.hi),mt=get(sc.h_mt,k.lo);
                    mx+=k.g*(pt+mt);my+=k.t*(p-m);ztx+=k.g*(get(sc.h_zt,k.hi)+get(sc.h_zt,k.lo));
                    zty+=k.t*(pz-mz);mug+=k.g*(get(sc.h_mu,k.hi)+get(sc.h_mu,k.lo));mgu+=k.u*(p+m);mtt+=k.t*(pt-mt);
                }
            }
            const float den=std::max(1e-8f,s);
            if(!linear){out[o]=v/den;continue;}
            b.geo[o]={1.f/den,0.f,0.f,0.f,0.f,0.f,0.f};
            const float inv_den=1.f/den,mean=v*inv_den;
            if(s>.025f){
                const float x=mx*inv_den,yy=my*inv_den,cx=ztx*inv_den-mean*x,cy=zty*inv_den-mean*yy;
                const float vx=mug*inv_den-x*x+reg,vy=mgu*inv_den-yy*yy+reg,xy=mtt*inv_den-x*yy;
                const float det=std::max(1e-10f,vx*vy-xy*xy);
                b.geo[o]={inv_den,x,yy,vx,vy,xy,det};
                out[o]=mean-(x*(vy*cx-xy*cy)+yy*(vx*cy-xy*cx))/det;
            }else out[o]=mean;
        }
    }
}

// Exact C++ port of sharp_physical.lattice(m, z, sigma, scale, linear)
// m, z are Hq x Wq x 3 (Hq = H1 * 4, Wq = W1 * 4). Output is (H1 * scale) x (W1 * scale) x 3.
// Re-project a new right-hand side through a fixed full Q4 mass geometry.
// Signed-zero terms and the reflected stencils follow the original dense route.
extern "C" bool hq40_rhs_gpu(const float*,float*,int,int,int,int,const float*,const float*);
inline void hq40_lattice_rhs(const float* z,int Hq,int Wq,int step,int rad,float* out,LatticeScratch& sc,const FFG* geom){
    const int H=Hq/step,W=Wq/step,n=3*W;const float *kg=sc.kg.data()+rad,*kt=sc.kt.data()+rad;
    sc.v_acc.resize(size_t(H)*n*3);
    if(hq40_rhs_gpu(z,sc.v_acc.data(),Hq,Wq,step,rad,sc.kg.data(),sc.kt.data())){
        for(size_t i=0;i<size_t(H)*n;i++){const auto& f=geom[i];const float* u=sc.v_acc.data()+i*3;
            float m=u[0]*f.id;if(f.det>0.f){const float cx=u[1]*f.id-m*f.x,cy=u[2]*f.id-m*f.y;
                out[i]=m-(f.x*(f.vy*cx-f.xy*cy)+f.y*(f.vx*cy-f.xy*cx))/f.det;}else out[i]=m;
        }
        return;
    }
    sc.h_zg.resize(size_t(Hq)*n);sc.h_zt.resize(size_t(Hq)*n);
    for(int y=0;y<Hq;y++){
        const float* s=z+size_t(y)*Wq*3;float* a=sc.h_zg.data()+size_t(y)*n,*b=sc.h_zt.data()+size_t(y)*n;
        for(int x=0;x<W;x++){
            const int q=x*step;float g[3]{},t[3]{};
            if(q>=rad&&q+rad<Wq){
                for(int c=0;c<3;++c)g[c]=kg[0]*s[q*3+c];
                for(int k=1;k<=rad;++k){const auto *lo=s+(q-k)*3,*hi=s+(q+k)*3;
                    for(int c=0;c<3;++c){const float sum=hi[c]+lo[c],diff=hi[c]-lo[c];
                        g[c]=std::fma(kg[k],sum,g[c]);t[c]=std::fma(kt[k],diff,t[c]);}}
            }else{
                for(int k=-rad;k<=rad;k++){
                    const auto *p=s+idx_reflect101_cv(q+k,Wq)*3;for(int c=0;c<3;c++){g[c]=std::fma(kg[k],p[c],g[c]);t[c]=std::fma(kt[k],p[c],t[c]);}
                }
            }
            for(int c=0;c<3;++c){a[3*x+c]=g[c];b[3*x+c]=t[c];}
        }
    }
    sc.v_acc.resize(size_t(3)*n);float* v=sc.v_acc.data(),*tx=v+n,*ty=tx+n;
    for(int y=0;y<H;y++){
        const int q=y*step;const size_t base=size_t(q)*n;
        for(int i=0;i<n;i++){v[i]=kg[0]*sc.h_zg[base+i];tx[i]=kg[0]*sc.h_zt[base+i];ty[i]=0.f;}
        for(int k=1;k<=rad;k++){
            const size_t l=size_t(idx_reflect101_cv(q-k,Hq))*n,r=size_t(idx_reflect101_cv(q+k,Hq))*n;
            for(int i=0;i<n;i++){
                const float ga=sc.h_zg[l+i],gb=sc.h_zg[r+i];
                v[i]+=kg[k]*(gb+ga);tx[i]+=kg[k]*(sc.h_zt[r+i]+sc.h_zt[l+i]);ty[i]+=kt[k]*(gb-ga);
            }
        }
        const auto *g=geom+size_t(y)*n;float *dst=out+size_t(y)*n;
        for(int i=0;i<n;i++){
            const auto& f=g[i];const float m=v[i]*f.id;
            if(f.det>0.f){const float cx=tx[i]*f.id-m*f.x,cy=ty[i]*f.id-m*f.y;
                dst[i]=m-(f.x*(f.vy*cx-f.xy*cy)+f.y*(f.vx*cy-f.xy*cx))/f.det;}
            else dst[i]=m;
        }
    }
}

inline void lattice_hwc3(
    const float* __restrict m, const float* __restrict z,
    int Hq, int Wq, double sigma, int scale, bool linear,
    float* __restrict out, LatticeScratch& sc
) {
    const int rad = int(std::ceil(3.5 * sigma * double(kQ)));
    const int step = kQ / scale;
    const int Ho = Hq / step;
    const int Wo = Wq / step;
    const int klen = 2 * rad + 1;
    sc.kg.resize(size_t(klen));
    sc.kt.resize(size_t(klen));
    sc.ku.resize(size_t(klen));
    for (int k = -rad; k <= rad; ++k) {
        const double pos = double(k) / double(kQ);
        const double g = std::exp(-0.5 * (pos / sigma) * (pos / sigma));
        sc.kg[size_t(k + rad)] = float(g);
        sc.kt[size_t(k + rad)] = float(g * pos);
        sc.ku[size_t(k + rad)] = float(g * pos * pos);
    }

    if(sc.ff_compact && !linear && sigma==1.05 && scale==1 && sc.ff_id[2]==m){
        // Apple M1 ordered binary: the symmetric 15-tap horizontal kernel
        // processes 1..8 in its vectorized group and finishes 9..15 with
        // scalar FMA. On the native lattice only taps 4,8,12 have mass.
        auto &b=sc.ff_bank[2];const int w=b.w,h=b.h;const size_t st=size_t(w)*3;
        sc.h_mg.resize(st*h);sc.h_zg.resize(st*h);
        const float *kg=sc.kg.data()+rad;
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            size_t o=size_t(y)*st+x*3;
            for(int c=0;c<3;c++){
                auto calc=[&](const float*row){
                    if(x*4>=rad && x*4+rad<w*4){
#if defined(__clang__)
                        #pragma clang fp contract(off)
#endif
                        const float *p=row+3*x+c;
                        float v=kg[0]*p[0];
                        v+=kg[4]*(p[-3]+p[3]);
                        v+=kg[8]*(p[-6]+p[6]);
                        return std::fma(kg[12],p[-9]+p[9],v);
                    }
                    float v=0.f;for(int j=-rad;j<=rad;j++){
                        int k=idx_reflect101_cv(x*4+j,w*4);
                        if(!(k&3))v=std::fma(kg[j],row[(k/4)*3+c],v);
                    }
                    return v;
                };
                sc.h_mg[o+c]=calc(b.m.data()+y*st);sc.h_zg[o+c]=calc(b.z.data()+y*st);
            }
        }
        sc.v_acc.resize(2*st);float *M=sc.v_acc.data(),*V=M+st;
        for(int y=0;y<h;y++){
            size_t o=size_t(y)*st;
            for(size_t i=0;i<st;i++){M[i]=kg[0]*sc.h_mg[o+i];V[i]=kg[0]*sc.h_zg[o+i];}
            for(int j=1;j<=rad;j++){
                int l=idx_reflect101_cv(y*4-j,h*4),r=idx_reflect101_cv(y*4+j,h*4);
                if((l&3)&&(r&3))continue;
                for(size_t i=0;i<st;i++){
                    float lm=(l&3)?0.f:sc.h_mg[size_t(l/4)*st+i],lz=(l&3)?0.f:sc.h_zg[size_t(l/4)*st+i];
                    float rm=(r&3)?0.f:sc.h_mg[size_t(r/4)*st+i],rz=(r&3)?0.f:sc.h_zg[size_t(r/4)*st+i];
                    M[i]=std::fma(kg[j],rm+lm,M[i]);V[i]=std::fma(kg[j],rz+lz,V[i]);
                }
            }
            for(size_t i=0;i<st;i++)out[o+i]=V[i]/std::max(1.e-8f,M[i]);
        }
        return;
    }

    if(sc.ff_compact && scale==1 && linear){
        for(int i=0;i<3;i++)if(sc.ff_id[i]==m){auto &b=sc.ff_bank[i];ff_lattice(b,b.z.data(),sigma,linear,out,sc);return;}
    }
    int dense_slot=-1;
    bool reuse_dense=false;
    if(linear&&!sc.ff_compact){
        for(int j=0;j<3;j++)if(sc.dense_key[j]==m){dense_slot=j;break;}
        if(dense_slot>=0){
            auto& g=sc.dense_geo[dense_slot];const size_t np=size_t(Ho)*Wo*3;
            reuse_dense=g.size()==np&&sc.dense_sig[dense_slot]==sigma;
            if(!reuse_dense){g.resize(np);sc.dense_sig[dense_slot]=sigma;}
        }
    }
    if(reuse_dense){hq40_lattice_rhs(z,Hq,Wq,step,rad,out,sc,sc.dense_geo[dense_slot].data());return;}
    const size_t h_sz = size_t(Hq) * size_t(Wo) * 3u;
    sc.h_mg.resize(h_sz);
    sc.h_zg.resize(h_sz);
    if (linear) {
        sc.h_mt.resize(h_sz);
        sc.h_mu.resize(h_sz);
        sc.h_zt.resize(h_sz);
    }

    const float* __restrict kg = sc.kg.data();
    const float* __restrict kt = sc.kt.data();
    const float* __restrict ku = sc.ku.data();

    // Horizontal correlation evaluated only at subsampled columns xq = xo * step (BORDER_REFLECT_101)
    for (int yq = 0; yq < Hq; ++yq) {
        const float* __restrict mrow = m + size_t(yq) * size_t(Wq) * 3u;
        const float* __restrict zrow = z + size_t(yq) * size_t(Wq) * 3u;
        const size_t dbase = size_t(yq) * size_t(Wo) * 3u;
        float* __restrict dmg = sc.h_mg.data() + dbase;
        float* __restrict dzg = sc.h_zg.data() + dbase;
        // Empty Q4 rows have neither signal nor mass for any of the three
        // channels. Replicate their exact +0 moments, also for signed slopes.
        // Check both bit patterns (-0 is deliberately not treated as empty).
        bool zero=true;
        for(size_t i=0;i<size_t(Wq)*3;i+=1){
            uint32_t a,b;std::memcpy(&a,mrow+i,4);std::memcpy(&b,zrow+i,4);
            if(a||b){zero=false;break;}
        }
        if(zero){
            const size_t len=size_t(Wo)*3;
            std::fill_n(dmg,len,0.f);std::fill_n(dzg,len,0.f);
            if(linear){std::fill_n(sc.h_mt.data()+dbase,len,0.f);std::fill_n(sc.h_mu.data()+dbase,len,0.f);
                       std::fill_n(sc.h_zt.data()+dbase,len,0.f);}
            continue;
        }

        if (!linear) {
            for (int xo = 0; xo < Wo; ++xo) {
                const int xq = xo * step;
                float mg0 = 0.0f, mg1 = 0.0f, mg2 = 0.0f;
                float zg0 = 0.0f, zg1 = 0.0f, zg2 = 0.0f;
                if (xq >= rad && xq + rad < Wq) {
                    const float g0 = kg[rad];
                    const float* mp0 = mrow + size_t(xq) * 3u;
                    const float* zp0 = zrow + size_t(xq) * 3u;
                    mg0 = g0 * mp0[0]; mg1 = g0 * mp0[1]; mg2 = g0 * mp0[2];
                    zg0 = g0 * zp0[0]; zg1 = g0 * zp0[1]; zg2 = g0 * zp0[2];
                    for (int k = 1; k <= rad; ++k) {
                        const float gk = kg[rad + k];
                        const float* mm = mrow + size_t(xq - k) * 3u;
                        const float* mp = mrow + size_t(xq + k) * 3u;
                        const float* zm = zrow + size_t(xq - k) * 3u;
                        const float* zp = zrow + size_t(xq + k) * 3u;
                        mg0 += gk * (mm[0] + mp[0]); mg1 += gk * (mm[1] + mp[1]); mg2 += gk * (mm[2] + mp[2]);
                        zg0 += gk * (zm[0] + zp[0]); zg1 += gk * (zm[1] + zp[1]); zg2 += gk * (zm[2] + zp[2]);
                    }
                } else {
                    for (int k = -rad; k <= rad; ++k) {
                        const float gk = kg[rad + k];
                        const int xi = idx_reflect101_cv(xq + k, Wq);
                        const float* mp = mrow + size_t(xi) * 3u;
                        const float* zp = zrow + size_t(xi) * 3u;
                        mg0 += gk * mp[0]; mg1 += gk * mp[1]; mg2 += gk * mp[2];
                        zg0 += gk * zp[0]; zg1 += gk * zp[1]; zg2 += gk * zp[2];
                    }
                }
                dmg[xo * 3 + 0] = mg0; dmg[xo * 3 + 1] = mg1; dmg[xo * 3 + 2] = mg2;
                dzg[xo * 3 + 0] = zg0; dzg[xo * 3 + 1] = zg1; dzg[xo * 3 + 2] = zg2;
            }
        } else {
            float* __restrict dmt = sc.h_mt.data() + dbase;
            float* __restrict dmu = sc.h_mu.data() + dbase;
            float* __restrict dzt = sc.h_zt.data() + dbase;
            for (int xo = 0; xo < Wo; ++xo) {
                const int xq = xo * step;
                float mg0 = 0.0f, mg1 = 0.0f, mg2 = 0.0f;
                float mt0 = 0.0f, mt1 = 0.0f, mt2 = 0.0f;
                float mu0 = 0.0f, mu1 = 0.0f, mu2 = 0.0f;
                float zg0 = 0.0f, zg1 = 0.0f, zg2 = 0.0f;
                float zt0 = 0.0f, zt1 = 0.0f, zt2 = 0.0f;
                if (xq >= rad && xq + rad < Wq) {
                    const float g0 = kg[rad];
                    const float* mp0 = mrow + size_t(xq) * 3u;
                    const float* zp0 = zrow + size_t(xq) * 3u;
                    mg0 = g0 * mp0[0]; mg1 = g0 * mp0[1]; mg2 = g0 * mp0[2];
                    zg0 = g0 * zp0[0]; zg1 = g0 * zp0[1]; zg2 = g0 * zp0[2];
                    for (int k = 1; k <= rad; ++k) {
                        const float gk = kg[rad + k];
                        const float tk = kt[rad + k]; // note kt[rad - k] == -tk
                        const float uk = ku[rad + k];
                        const float* mm = mrow + size_t(xq - k) * 3u;
                        const float* mp = mrow + size_t(xq + k) * 3u;
                        const float* zm = zrow + size_t(xq - k) * 3u;
                        const float* zp = zrow + size_t(xq + k) * 3u;
                        const float ms0 = mp[0] + mm[0], ms1 = mp[1] + mm[1], ms2 = mp[2] + mm[2];
                        const float md0 = mp[0] - mm[0], md1 = mp[1] - mm[1], md2 = mp[2] - mm[2];
                        const float zs0 = zp[0] + zm[0], zs1 = zp[1] + zm[1], zs2 = zp[2] + zm[2];
                        const float zd0 = zp[0] - zm[0], zd1 = zp[1] - zm[1], zd2 = zp[2] - zm[2];
                        mg0 += gk * ms0; mg1 += gk * ms1; mg2 += gk * ms2;
                        mt0 += tk * md0; mt1 += tk * md1; mt2 += tk * md2;
                        mu0 += uk * ms0; mu1 += uk * ms1; mu2 += uk * ms2;
                        zg0 += gk * zs0; zg1 += gk * zs1; zg2 += gk * zs2;
                        zt0 += tk * zd0; zt1 += tk * zd1; zt2 += tk * zd2;
                    }
                } else {
                    for (int k = -rad; k <= rad; ++k) {
                        const float gk = kg[rad + k];
                        const float tk = kt[rad + k];
                        const float uk = ku[rad + k];
                        const int xi = idx_reflect101_cv(xq + k, Wq);
                        const float* mp = mrow + size_t(xi) * 3u;
                        const float* zp = zrow + size_t(xi) * 3u;
                        mg0 += gk * mp[0]; mg1 += gk * mp[1]; mg2 += gk * mp[2];
                        mt0 += tk * mp[0]; mt1 += tk * mp[1]; mt2 += tk * mp[2];
                        mu0 += uk * mp[0]; mu1 += uk * mp[1]; mu2 += uk * mp[2];
                        zg0 += gk * zp[0]; zg1 += gk * zp[1]; zg2 += gk * zp[2];
                        zt0 += tk * zp[0]; zt1 += tk * zp[1]; zt2 += tk * zp[2];
                    }
                }
                dmg[xo * 3 + 0] = mg0; dmg[xo * 3 + 1] = mg1; dmg[xo * 3 + 2] = mg2;
                dmt[xo * 3 + 0] = mt0; dmt[xo * 3 + 1] = mt1; dmt[xo * 3 + 2] = mt2;
                dmu[xo * 3 + 0] = mu0; dmu[xo * 3 + 1] = mu1; dmu[xo * 3 + 2] = mu2;
                dzg[xo * 3 + 0] = zg0; dzg[xo * 3 + 1] = zg1; dzg[xo * 3 + 2] = zg2;
                dzt[xo * 3 + 0] = zt0; dzt[xo * 3 + 1] = zt1; dzt[xo * 3 + 2] = zt2;
            }
        }
    }

    // Vertical correlation evaluated only at yq = yo * step (contiguous row-wise SIMD across w3)
    const size_t w3 = size_t(Wo) * 3u;
    const float reg = float(0.035 * sigma * sigma);
    sc.v_acc.resize((linear ? 9u : 2u) * w3);
    for (int yo = 0; yo < Ho; ++yo) {
        const int yq = yo * step;
        float* __restrict drow = out + size_t(yo) * w3;
        const float g0 = kg[rad];
        if (!linear) {
            float* __restrict s_row = sc.v_acc.data();
            float* __restrict v_row = s_row + w3;
            const float* __restrict mg0 = sc.h_mg.data() + size_t(yq) * w3;
            const float* __restrict zg0 = sc.h_zg.data() + size_t(yq) * w3;
            for (size_t i = 0; i < w3; ++i) {
                s_row[i] = g0 * mg0[i];
                v_row[i] = g0 * zg0[i];
            }
            for (int k = 1; k <= rad; ++k) {
                const float gk = kg[rad + k];
                const size_t rm = size_t(idx_reflect101_cv(yq - k, Hq)) * w3;
                const size_t rp = size_t(idx_reflect101_cv(yq + k, Hq)) * w3;
                const float* __restrict mgm = sc.h_mg.data() + rm;
                const float* __restrict mgp = sc.h_mg.data() + rp;
                const float* __restrict zgm = sc.h_zg.data() + rm;
                const float* __restrict zgp = sc.h_zg.data() + rp;
                for (size_t i = 0; i < w3; ++i) {
                    s_row[i] += gk * (mgp[i] + mgm[i]);
                    v_row[i] += gk * (zgp[i] + zgm[i]);
                }
            }
            for (size_t i = 0; i < w3; ++i) {
                drow[i] = v_row[i] / std::max(1e-8f, s_row[i]);
            }
        } else {
            float* __restrict s_row = sc.v_acc.data();
            float* __restrict v_row = s_row + 1u * w3;
            float* __restrict mx_row = s_row + 2u * w3;
            float* __restrict my_row = s_row + 3u * w3;
            float* __restrict ztx_row = s_row + 4u * w3;
            float* __restrict zty_row = s_row + 5u * w3;
            float* __restrict mug_row = s_row + 6u * w3;
            float* __restrict mgu_row = s_row + 7u * w3;
            float* __restrict mtt_row = s_row + 8u * w3;
            const size_t r0 = size_t(yq) * w3;
            const float* __restrict mg0 = sc.h_mg.data() + r0;
            const float* __restrict mt0 = sc.h_mt.data() + r0;
            const float* __restrict mu0 = sc.h_mu.data() + r0;
            const float* __restrict zg0 = sc.h_zg.data() + r0;
            const float* __restrict zt0 = sc.h_zt.data() + r0;
            for (size_t i = 0; i < w3; ++i) {
                s_row[i] = g0 * mg0[i];
                v_row[i] = g0 * zg0[i];
                mx_row[i] = g0 * mt0[i];
                my_row[i] = 0.0f;
                ztx_row[i] = g0 * zt0[i];
                zty_row[i] = 0.0f;
                mug_row[i] = g0 * mu0[i];
                mgu_row[i] = 0.0f;
                mtt_row[i] = 0.0f;
            }
            for (int k = 1; k <= rad; ++k) {
                const float gk = kg[rad + k];
                const float tk = kt[rad + k];
                const float uk = ku[rad + k];
                const size_t rm = size_t(idx_reflect101_cv(yq - k, Hq)) * w3;
                const size_t rp = size_t(idx_reflect101_cv(yq + k, Hq)) * w3;
                const float* __restrict mgm = sc.h_mg.data() + rm, * __restrict mgp = sc.h_mg.data() + rp;
                const float* __restrict mtm = sc.h_mt.data() + rm, * __restrict mtp = sc.h_mt.data() + rp;
                const float* __restrict mum = sc.h_mu.data() + rm, * __restrict mup = sc.h_mu.data() + rp;
                const float* __restrict zgm = sc.h_zg.data() + rm, * __restrict zgp = sc.h_zg.data() + rp;
                const float* __restrict ztm = sc.h_zt.data() + rm, * __restrict ztp = sc.h_zt.data() + rp;
                for (size_t i = 0; i < w3; ++i) {
                    const float mgs = mgp[i] + mgm[i];
                    const float mgd = mgp[i] - mgm[i];
                    const float mts = mtp[i] + mtm[i];
                    const float mtd = mtp[i] - mtm[i];
                    const float zgs = zgp[i] + zgm[i];
                    const float zgd = zgp[i] - zgm[i];
                    s_row[i] += gk * mgs;
                    v_row[i] += gk * zgs;
                    mx_row[i] += gk * mts;
                    my_row[i] += tk * mgd;
                    ztx_row[i] += gk * (ztp[i] + ztm[i]);
                    zty_row[i] += tk * zgd;
                    mug_row[i] += gk * (mup[i] + mum[i]);
                    mgu_row[i] += uk * mgs;
                    mtt_row[i] += tk * mtd;
                }
            }
            for (size_t i = 0; i < w3; ++i) {
                const float s = s_row[i];
                const float den = std::max(1e-8f, s);
                const float inv_den = 1.0f / den;
                const float mean = v_row[i] * inv_den;
                if (s > 0.025f) {
                    const float mx = mx_row[i] * inv_den;
                    const float my = my_row[i] * inv_den;
                    const float cx = ztx_row[i] * inv_den - mean * mx;
                    const float cy = zty_row[i] * inv_den - mean * my;
                    const float vx = mug_row[i] * inv_den - mx * mx + reg;
                    const float vy = mgu_row[i] * inv_den - my * my + reg;
                    const float xy = mtt_row[i] * inv_den - mx * my;
                    const float det = std::max(1e-10f, vx * vy - xy * xy);
                    if(dense_slot>=0)sc.dense_geo[dense_slot][size_t(yo)*w3+i]={inv_den,mx,my,vx,vy,xy,det};
                    drow[i] = mean - (mx * (vy * cx - xy * cy) + my * (vx * cy - xy * cx)) / det;
                } else {
                    if(dense_slot>=0)sc.dense_geo[dense_slot][size_t(yo)*w3+i]={inv_den,0,0,0,0,0,0};
                    drow[i] = mean;
                }
            }
        }
    }
}

// Exact C++ port of joint_sharp.scatter(resolution, weights, values, sigma, scale)
// Separable 8-tap Lanczos-4 upsample onto Q=4 grid (BORDER_REFLECT_101) + sparse residual + lattice
inline void scatter_hwc3(
    const float* __restrict resolution, int Ho, int Wo,
    const float* __restrict weights, const float* __restrict values,
    const uint8_t* __restrict nz_q, uint8_t mask_bits,
    int Hq, int Wq, double sigma, int scale,
    float* __restrict out,
    std::vector<float>& up_h_buf, std::vector<float>& res_q_buf, LatticeScratch& lsc
) {
    const auto& D = dicts();
    const int step = kQ / scale; // 4 for 1x, 2 for 2x
    if(lsc.ff_compact && scale==1){
        for(int j=0;j<3;j++) if(lsc.ff_id[j]==weights){
            auto &b=lsc.ff_bank[j];const size_t n=b.m.size();res_q_buf.resize(n);
            for(size_t i=0;i<n;i++)res_q_buf[i]=(b.m[i]>0.f)?(b.z[i]-b.m[i]*resolution[i]):0.f;
            ff_lattice(b,res_q_buf.data(),sigma,true,out,lsc);return;
        }
    }
    up_h_buf.resize(size_t(Ho) * size_t(Wq) * 3u);

    // 1. Horizontal Lanczos-4 upsample: Ho x Wo -> Ho x Wq
    for (int yr = 0; yr < Ho; ++yr) {
        const float* __restrict srow = resolution + size_t(yr) * size_t(Wo) * 3u;
        float* __restrict drow = up_h_buf.data() + size_t(yr) * size_t(Wq) * 3u;
        for (int xq = 0; xq < Wq; ++xq) {
            const int i0 = xq / step;
            const int ph = xq % step;
            if (ph == 0) {
                const int xi = std::min(i0, Wo - 1);
                drow[xq * 3 + 0] = srow[xi * 3 + 0];
                drow[xq * 3 + 1] = srow[xi * 3 + 1];
                drow[xq * 3 + 2] = srow[xi * 3 + 2];
            } else {
                const float* __restrict lw = (scale == 1) ? D.lanczos_s1[ph] : D.lanczos_s2[ph];
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                if (i0 >= 3 && i0 + 4 < Wo) {
                    for (int k = 0; k < 8; ++k) {
                        const float wk = lw[k];
                        const float* p = srow + size_t(i0 + k - 3) * 3u;
                        a0 += wk * p[0]; a1 += wk * p[1]; a2 += wk * p[2];
                    }
                } else {
                    for (int k = 0; k < 8; ++k) {
                        const float wk = lw[k];
                        const float* p = srow + size_t(idx_reflect101_cv(i0 + k - 3, Wo)) * 3u;
                        a0 += wk * p[0]; a1 += wk * p[1]; a2 += wk * p[2];
                    }
                }
                drow[xq * 3 + 0] = a0; drow[xq * 3 + 1] = a1; drow[xq * 3 + 2] = a2;
            }
        }
    }

    // 2. Vertical Lanczos-4 upsample + sparse residual: values - weights * measured
    const size_t wq3 = size_t(Wq) * 3u;
    res_q_buf.resize(size_t(Hq) * wq3);
    for (int yq = 0; yq < Hq; ++yq) {
        const int i0 = yq / step;
        const int ph = yq % step;
        const float* __restrict wrow = weights + size_t(yq) * wq3;
        const float* __restrict vrow = values + size_t(yq) * wq3;
        const uint8_t* __restrict nz_row = nz_q + size_t(yq) * size_t(Wq);
        float* __restrict rrow = res_q_buf.data() + size_t(yq) * wq3;
        if (ph == 0) {
            const float* __restrict mrow = up_h_buf.data() + size_t(std::min(i0, Ho - 1)) * wq3;
            for (int xq = 0; xq < Wq; ++xq) {
                const size_t i = size_t(xq) * 3u;
                if ((nz_row[xq] & mask_bits) == 0u) {
                    rrow[i] = 0.0f; rrow[i + 1] = 0.0f; rrow[i + 2] = 0.0f;
                    continue;
                }
                rrow[i]     = (wrow[i]     > 0.0f) ? (vrow[i]     - wrow[i]     * mrow[i])     : 0.0f;
                rrow[i + 1] = (wrow[i + 1] > 0.0f) ? (vrow[i + 1] - wrow[i + 1] * mrow[i + 1]) : 0.0f;
                rrow[i + 2] = (wrow[i + 2] > 0.0f) ? (vrow[i + 2] - wrow[i + 2] * mrow[i + 2]) : 0.0f;
            }
        } else {
            const float* __restrict lw = (scale == 1) ? D.lanczos_s1[ph] : D.lanczos_s2[ph];
            const float* rows[8];
            for (int k = 0; k < 8; ++k) {
                rows[k] = up_h_buf.data() + size_t(idx_reflect101_cv(i0 + k - 3, Ho)) * wq3;
            }
            for (int xq = 0; xq < Wq; ++xq) {
                const size_t i = size_t(xq) * 3u;
                if ((nz_row[xq] & mask_bits) == 0u) {
                    rrow[i] = 0.0f; rrow[i + 1] = 0.0f; rrow[i + 2] = 0.0f;
                    continue;
                }
                for (size_t c = 0; c < 3u; ++c) {
                    const size_t ic = i + c;
                    const float w = wrow[ic];
                    if (w > 0.0f) {
                        const float meas = lw[0] * rows[0][ic] + lw[1] * rows[1][ic] + lw[2] * rows[2][ic] + lw[3] * rows[3][ic] +
                                           lw[4] * rows[4][ic] + lw[5] * rows[5][ic] + lw[6] * rows[6][ic] + lw[7] * rows[7][ic];
                        rrow[ic] = vrow[ic] - w * meas;
                    } else {
                        rrow[ic] = 0.0f;
                    }
                }
            }
        }
    }

    // 3. Local-linear MLS lattice projection back to output grid
    lattice_hwc3(weights, res_q_buf.data(), Hq, Wq, sigma, scale, true, out, lsc);
}

struct Proposal {
    int y = 0;
    int x = 0;
    float nx = 1.0f;
    float ny = 0.0f;
    float coh = 0.0f;
};

// Exact C++ port of sharp_physical.proposals(pilot) with optional global cell alignment
inline std::vector<Proposal> find_proposals(
    const float* __restrict pilot, int H1, int W1,
    int global_y0, int global_x0, int full_H1, int full_W1,
    std::vector<float>& scratch_a, std::vector<float>& scratch_b
) {
    std::vector<Proposal> centres;
    if (H1 < 19 || W1 < 19) return centres;

    const size_t n1 = size_t(H1) * size_t(W1);
    std::vector<float> sm(n1 * 3u);
    gaussian_filter_hwc3_reflect(pilot, sm.data(), H1, W1, 0.95, 4.0, scratch_a, scratch_b);

    std::vector<float> gxx(n1, 0.0f), gxy(n1, 0.0f), gyy(n1, 0.0f), mag(n1, 0.0f);
    for (int y = 0; y < H1; ++y) {
        const int ym = std::max(0, y - 1), yp = std::min(H1 - 1, y + 1);
        const float wy = (y > 0 && y + 1 < H1) ? 0.5f : 1.0f;
        for (int x = 0; x < W1; ++x) {
            const int xm = std::max(0, x - 1), xp = std::min(W1 - 1, x + 1);
            const float wx = (x > 0 && x + 1 < W1) ? 0.5f : 1.0f;
            float xx = 0.0f, xy = 0.0f, yy = 0.0f;
            for (int c = 0; c < 3; ++c) {
                const float gx = wx * (sm[(size_t(y) * W1 + xp) * 3u + c] - sm[(size_t(y) * W1 + xm) * 3u + c]);
                const float gy = wy * (sm[(size_t(yp) * W1 + x) * 3u + c] - sm[(size_t(ym) * W1 + x) * 3u + c]);
                xx += gx * gx;
                xy += gx * gy;
                yy += gy * gy;
            }
            const size_t i = size_t(y) * W1 + x;
            gxx[i] = xx;
            gxy[i] = xy;
            gyy[i] = yy;
            mag[i] = std::sqrt(xx + yy);
        }
    }

    std::vector<float> aa(n1), ab(n1), bb(n1);
    gaussian_filter_hw1_reflect(gxx.data(), aa.data(), H1, W1, 2.5, 4.0, scratch_a, scratch_b);
    gaussian_filter_hw1_reflect(gxy.data(), ab.data(), H1, W1, 2.5, 4.0, scratch_a, scratch_b);
    gaussian_filter_hw1_reflect(gyy.data(), bb.data(), H1, W1, 2.5, 4.0, scratch_a, scratch_b);

    auto bilerp_r101 = [&](float fx, float fy) -> float {
        const int x0 = int(std::floor(fx));
        const int y0 = int(std::floor(fy));
        const float tx = fx - float(x0);
        const float ty = fy - float(y0);
        const int rx0 = idx_reflect101_cv(x0, W1);
        const int rx1 = idx_reflect101_cv(x0 + 1, W1);
        const int ry0 = idx_reflect101_cv(y0, H1);
        const int ry1 = idx_reflect101_cv(y0 + 1, H1);
        const float v00 = mag[size_t(ry0) * W1 + rx0];
        const float v01 = mag[size_t(ry0) * W1 + rx1];
        const float v10 = mag[size_t(ry1) * W1 + rx0];
        const float v11 = mag[size_t(ry1) * W1 + rx1];
        return (1.0f - ty) * ((1.0f - tx) * v00 + tx * v01) +
               ty * ((1.0f - tx) * v10 + tx * v11);
    };

    // Align 7x7 cell origins to global coordinates (9 + 7*k) so multi-tile & stripe halos agree
    int y_start = 9;
    if (global_y0 > 0) {
        const int gy_min = std::max(9, global_y0 + 9);
        const int rem = (gy_min - 9) % 7;
        const int gy_aligned = rem == 0 ? gy_min : (gy_min + (7 - rem));
        y_start = gy_aligned - global_y0;
    }
    int x_start = 9;
    if (global_x0 > 0) {
        const int gx_min = std::max(9, global_x0 + 9);
        const int rem = (gx_min - 9) % 7;
        const int gx_aligned = rem == 0 ? gx_min : (gx_min + (7 - rem));
        x_start = gx_aligned - global_x0;
    }

    for (int y = y_start; y < H1 - 9; y += 7) {
        if (full_H1 > 0 && (global_y0 + y) >= full_H1 - 9) break;
        const int je = std::min(7, H1 - y);
        for (int x = x_start; x < W1 - 9; x += 7) {
            if (full_W1 > 0 && (global_x0 + x) >= full_W1 - 9) break;
            const int ie = std::min(7, W1 - x);
            float best_z=-1.f,best_phi=0,best_coh=0;int best_j=0,best_i=0;
            for(int jj=0;jj<je;jj++)for(int ii=0;ii<ie;ii++){
                int yy=y+jj,xx=x+ii;size_t i=size_t(yy)*W1+xx;
                const double da=double(aa[i])-double(bb[i]),db=2.*double(ab[i]);
                const double den=std::max(1e-15,double(aa[i])+double(bb[i]));
                // ||(a,b)||2 <= ||(a,b)||1. Round the bound outwards.
                const float ub=float((std::abs(da)+std::abs(db))*(1.+0x1p-48)/den);
                if(mag[i]*ub<=std::max(1e-6f,best_z))continue;
                const float coh=float(std::hypot(da,db)/den),z=mag[i]*coh;
                if(z<=std::max(1e-6f,best_z))continue;
                const double ph=.5*std::atan2(db,da);
                const float nx=float(1.2*std::cos(ph)),ny=float(1.2*std::sin(ph));
                float up=bilerp_r101(float(xx)+nx,float(yy)+ny),dn=bilerp_r101(float(xx)-nx,float(yy)-ny);
                if(mag[i]>=std::max(up,dn)*(1.f-1e-7f)){
                    best_z=z;best_phi=float(ph);best_coh=coh;best_j=jj;best_i=ii;
                }
            }
            if(best_z>1e-6f && best_coh>.28f)
                centres.push_back({y+best_j,x+best_i,std::cos(best_phi),std::sin(best_phi),best_coh});

        }
    }
    return centres;
}

struct Fit1D {
    bool valid = false;
    double width = 0.0;
    double centre = 0.0;
    double amplitude = 0.0;
    double low = 0.0;
    double explained = 0.0;
    double shape = 0.0;
    double err = 0.0;
};

struct M5ColHist{double z[2][kColBins][3],w[2][kColBins][3],noise[3];};
struct F2Hist{double mass[3][3][kStepBins],vals[3][3][kStepBins];};
struct F2Batch{
    static constexpr int A=kStepAtoms,K=kStepBinsPad,M=4*A;
    std::vector<float> rhs,result;std::vector<double> norms,ranges;bool valid=false;
    bool scheduled=false;
    std::vector<double> native_mass;
    using Gemm=void(*)(int,int,int,int,int,int,float,const float*,int,const float*,int,float,float*,int);
    void prepare(const std::vector<F2Hist>& h){
        static const Gemm gemm=[]()->Gemm{
#if defined(__APPLE__)
            void *p=dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate",RTLD_LOCAL|RTLD_LAZY);
            return p?reinterpret_cast<Gemm>(dlsym(p,"cblas_sgemm$NEWLAPACK")):nullptr;
#else
            return nullptr;
#endif
        }();
        if(!gemm)return;
        struct F2Matrix{alignas(64) float a[M][K],cov[2*A][K];F2Matrix(){const auto &d=dicts();
            for(int j=0;j<A;j++)for(int i=0;i<K;i++){a[j][i]=float(d.dic[j][i]);a[j+A][i]=float(d.dic2[j][i]);a[j+2*A][i]=float(d.ridge[j][i]);a[j+3*A][i]=float(d.ridge2[j][i]);cov[j][i]=a[j][i];cov[j+A][i]=a[j+2*A][i];}}};
        static const F2Matrix mat;
        int n=int(h.size())*6;rhs.assign(size_t(2*n)*K,0.f);result.resize(size_t(n)*6*A);norms.assign(n,0.);ranges.assign(n,0.);
        native_mass.resize(n);
        for(int r=0;r<n;r++){
            const auto& hh=h[r/6];const auto *w=hh.mass[(r%6)/3][r%3],*z=hh.vals[(r%6)/3][r%3];
            double sum=0,avg=0,p[kStepBins],weights[kStepBins];for(int i=0;i<kStepBins;i++)sum+=w[i];
            native_mass[r]=sum;
            if(sum<=1e-8)continue;
            double inv=1./sum;float *W=&rhs[size_t(2*r)*K],*P=W+K;
            for(int i=0;i<kStepBins;i++){
                p[i]=z[i]/std::max(w[i],1e-10);ranges[r]=std::max(ranges[r],std::abs(p[i]));
                weights[i]=w[i]*inv;avg+=weights[i]*p[i];W[i]=float(weights[i]);
            }
            for(int i=0;i<kStepBins;i++){double v=weights[i]*(p[i]-avg);P[i]=float(v);norms[r]+=std::abs(v);}
        }
        gemm(101,111,112,n,M,K,1.f,rhs.data(),2*K,mat.a[0],K,0.f,result.data(),6*A);
        gemm(101,111,112,n,2*A,K,1.f,rhs.data()+K,2*K,mat.cov[0],K,0.f,result.data()+M,6*A);valid=true;
    }
};

inline Fit1D fit_1d_profile(const double prof[kStepBins], const double wt[kStepBins], bool is_line,const F2Batch *batch=nullptr,int qidx=-1) noexcept {
    (void)batch;(void)qidx;
    Fit1D res;
    double total = 0.0, left12 = 0.0, right12 = 0.0;
    for (int b = 0; b < kStepBins; ++b) total += wt[b];
    if (total <= 1e-8) return res;
    for (int b = 0; b < 12; ++b) {
        left12 += wt[b];
        right12 += wt[kStepBins - 12 + b];
    }
    if (std::min(left12, right12) < 0.02 * total) return res;

    const auto& D = dicts();
    double weight[kStepBinsPad]{};
    double w_prof[kStepBinsPad]{};
    const double inv_tot = 1.0 / total;
    double avg = 0.0;
    for (int b = 0; b < kStepBins; ++b) {
        weight[b] = wt[b] * inv_tot;
        avg += weight[b] * prof[b];
    }
    double den = 0.0;
    for (int b = 0; b < kStepBins; ++b) {
        const double dp = prof[b] - avg;
        w_prof[b] = weight[b] * dp;
        den += w_prof[b] * dp;
    }
    den = std::max(1e-13, den);

    int best_ix = 0;
    double best_score = -1.0;
    double best_cov = 0.0, best_var = 1.0, best_df = 0.0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if(batch && batch->valid && qidx>=0 &&
       batch->norms[qidx]>std::max(16.*std::sqrt(double(std::numeric_limits<float>::min())),0x1p-24*batch->ranges[qidx]) &&
       batch->norms[qidx]<std::sqrt(double(std::numeric_limits<float>::max())/kStepAtoms)/256.){
        const auto &d=is_line?D.ridge:D.dic,&d2=is_line?D.ridge2:D.dic2;
        const float *row=batch->result.data()+size_t(qidx)*(batch->scheduled?3:6)*kStepAtoms;
        const float *df=row+(batch->scheduled?0:int(is_line)*2*kStepAtoms),*sq=df+kStepAtoms;
        const float *cc=row+(batch->scheduled?2:(4+int(is_line)))*kStepAtoms;
        // Bound an IEEE fp32 dot and the ordered fp64 dot separately:
        // <= gamma_104 sum|x*y| plus input conversion, without relying on
        // BLAS' contraction order. |d|<=1, sum(weights)~=1.
        constexpr double eps=0x1p-15;
        const float *approxw=batch->rhs.data()+size_t(2*qidx)*F2Batch::K;
        double ew=0.,ep=0.;
        for(int j=0;j<kStepBins;j++){
            ew+=std::abs(weight[j]-double(approxw[j]));
            ep+=std::abs(w_prof[j]-double(approxw[F2Batch::K+j]));
        }
        const double ed=eps+2*ew;
        const double ec=eps*batch->norms[qidx]+2*ep+0x1p-42*batch->ranges[qidx]+1.e-34;
        int guess=0;
        {
            float32x4_t best=vdupq_n_f32(-1.f);uint32x4_t idx=vdupq_n_u32(0),n={0,1,2,3};
            int i=0;
            for(;i+4<=kStepAtoms;i+=4){
                auto f=vld1q_f32(df+i),c=vld1q_f32(cc+i);
                auto var=vmaxq_f32(vdupq_n_f32(1e-10f),vfmsq_f32(vld1q_f32(sq+i),f,f));
                auto approx=vmulq_f32(vmulq_f32(c,c),vrecpeq_f32(var));
                auto test=vcgtq_f32(approx,best);idx=vbslq_u32(test,n,idx);best=vmaxq_f32(approx,best);
                n=vaddq_u32(n,vdupq_n_u32(4));
            }
            float a[4];uint32_t ix[4];vst1q_f32(a,best);vst1q_u32(ix,idx);
            int k=0;for(int j=1;j<4;j++)if(a[j]>a[k])k=j;guess=int(ix[k]);
        }

        auto exact=[&](int i){
            double f=0,s=0,c=0;
            for(int k=0;k<kStepBinsPad;k++){f=std::fma(d[i][k],weight[k],f);
                s=std::fma(d2[i][k],weight[k],s);c=std::fma(d[i][k],w_prof[k],c);}
            double v=std::max(1e-10,s-f*f),score=c*c/v;
            if(score>best_score||(score==best_score&&i<best_ix)){best_score=score;best_ix=i;best_df=f;best_var=v;best_cov=c;}
        };
        exact(guess);
        int f2last=0;
        const auto e=vdupq_n_f32(float(4*ed)),cb=vdupq_n_f32(float(ec*(1.+eps)+1.e-34));
        for(;f2last+4<=kStepAtoms;f2last+=4){
            auto f=vld1q_f32(df+f2last),z=vld1q_f32(cc+f2last);
            // Slightly widen the binary64 bounds before the fp32 comparison.
            auto lo=vmaxq_f32(vdupq_n_f32(9.999e-11f),vsubq_f32(vfmsq_f32(vld1q_f32(sq+f2last),f,f),vaddq_f32(e,e)));
            auto hi=vaddq_f32(vabsq_f32(z),cb);
            auto mask=vcgeq_f32(vmulq_n_f32(vmulq_f32(hi,hi),float(1+8*eps)),
                                vmulq_n_f32(lo,float(best_score*(1.-8*eps))));
            if(vmaxvq_u32(mask)){
                uint32_t a[4];vst1q_u32(a,mask);
                for(int j=0;j<4;j++)if(a[j]&&f2last+j!=guess)exact(f2last+j);
            }
        }

        for(;f2last<kStepAtoms;f2last++){
            const int i=f2last; double f=df[i],lo=std::max(1.e-10,sq[i]-f*f-4*ed),hi=std::abs(double(cc[i]))+ec;
            if(i!=guess && !(hi*hi*(1.+eps)<best_score*lo))exact(i);
        }
    }

    else{
    // Groups of eight independent atoms, in dictionary order. Dot products
    // still consume every (including padded) detector bin in increasing order.
    constexpr int pack=8,blocks=(kStepAtoms+pack-1)/pack;
    struct Packed {
        alignas(64) double d[2][blocks][kStepBinsPad][pack]{};
        alignas(64) double s[2][blocks][kStepBinsPad][pack]{};
        explicit Packed(const Dictionaries& z) {
            for(int mode=0;mode<2;++mode) for(int i=0;i<kStepAtoms;++i)
                for(int b=0;b<kStepBinsPad;++b){
                    d[mode][i/pack][b][i%pack]=(mode?z.ridge:z.dic)[i][b];
                    s[mode][i/pack][b][i%pack]=(mode?z.ridge2:z.dic2)[i][b];
                }
        }
    };
    static const Packed packed(D);
    for(int g=0;g<blocks;++g){
        float64x2_t df[4]{},sqw[4]{},cov[4]{};
        for(int b=0;b<kStepBinsPad;++b){
            const double* dp=packed.d[is_line][g][b],*vp=packed.s[is_line][g][b];
            const double wb=weight[b],wp=w_prof[b];
            for(int k=0;k<4;++k){
                const auto dv=vld1q_f64(dp+2*k),sv=vld1q_f64(vp+2*k);
                df[k]=vfmaq_n_f64(df[k],dv,wb);sqw[k]=vfmaq_n_f64(sqw[k],sv,wb);
                cov[k]=vfmaq_n_f64(cov[k],dv,wp);
            }
        }
        double dd[8],ss[8],cc[8];
        for(int k=0;k<4;++k) {vst1q_f64(dd+2*k,df[k]);vst1q_f64(ss+2*k,sqw[k]);vst1q_f64(cc+2*k,cov[k]);}
        for(int k=0;k<pack && g*pack+k<kStepAtoms;++k){
            const double var=std::max(1e-10,ss[k]-dd[k]*dd[k]);
            const double score=(cc[k]*cc[k])/var;
            if(score>best_score){best_score=score;best_ix=g*pack+k;best_cov=cc[k];best_var=var;best_df=dd[k];}
        }
    }
    }
#else

    const auto& dic = is_line ? D.ridge : D.dic;
    const auto& sq = is_line ? D.ridge2 : D.dic2;
    for (int ix = 0; ix < kStepAtoms; ++ix) {
        const double* __restrict d_row = dic[ix];
        const double* __restrict s_row = sq[ix];
        double df = 0.0, sqw = 0.0, cov = 0.0;
        for (int b = 0; b < kStepBinsPad; ++b) {
            df += d_row[b] * weight[b];
            sqw += s_row[b] * weight[b];
            cov += d_row[b] * w_prof[b];
        }
        const double var = std::max(1e-10, sqw - df * df);
        const double score = (cov * cov) / var;
        if (score > best_score) {
            best_score = score;
            best_ix = ix;
            best_cov = cov;
            best_var = var;
            best_df = df;
        }
    }

#endif
    const double delta = best_cov / best_var;
    const double err = std::max(0.0, den - best_score);
    double x_bar = 0.0;
    for (int b = 0; b < kStepBins; ++b) x_bar += weight[b] * D.axis49[b];
    double ramp = 0.0, vx = 0.0;
    for (int b = 0; b < kStepBins; ++b) {
        const double xc = D.axis49[b] - x_bar;
        ramp += w_prof[b] * xc;
        vx += weight[b] * xc * xc;
    }
    const double ramp_err = std::max(0.0, den - (ramp * ramp) / std::max(1e-10, vx));

    res.valid = true;
    res.width = D.scales273[best_ix];
    res.centre = D.centres273[best_ix];
    res.amplitude = delta;
    res.low = avg - delta * best_df;
    res.explained = best_score / den;
    res.shape = detail::clamp_v((ramp_err - err) / std::max(1e-12, ramp_err), 0.0, 1.0);
    res.err = err;
    return res;
}

// A scheduled row corresponds to one exact call which survived H4's donor
// gates. Keep the raw base/anchor histograms alive until both batches finish.
struct M5StepQuery{const double* w;const double* z;Fit1D* out;};
inline void m5_step_queries(std::vector<M5StepQuery>& requests,bool line,F2Batch& b){
    const int n=int(requests.size());if(!n)return;
    static constexpr int A=F2Batch::A,K=F2Batch::K,M=3*A;
    const auto& d=dicts();struct Tables {
        alignas(64) float pair[2][2*A][K]{};
        Tables(const Dictionaries& d){for(int i=0;i<A;++i)for(int j=0;j<K;++j){
            pair[0][i][j]=float(d.dic[i][j]);pair[0][A+i][j]=float(d.dic2[i][j]);
            pair[1][i][j]=float(d.ridge[i][j]);pair[1][A+i][j]=float(d.ridge2[i][j]);}}
    };static const Tables table(d);
    using Gemm=F2Batch::Gemm;static const Gemm gemm=[]()->Gemm{
#if defined(__APPLE__)
        void* p=dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate",RTLD_LOCAL|RTLD_LAZY);
        return p?reinterpret_cast<Gemm>(dlsym(p,"cblas_sgemm$NEWLAPACK")):nullptr;
#else
        return nullptr;
#endif
    }();
    b.scheduled=true;b.valid=false;
    std::vector<std::array<double,kStepBins>> prof(size_t(n),std::array<double,kStepBins>{});
    if(gemm&&n>=4){b.rhs.assign(size_t(n)*2*K,0.f);b.norms.assign(n,0.);b.ranges.assign(n,0.);b.result.resize(size_t(n)*M);}
    for(int i=0;i<n;++i){
        const auto& q=requests[i];double sum=0.,avg=0.,weight[kStepBins];
        for(int j=0;j<kStepBins;++j){prof[i][j]=q.z[j]/std::max(q.w[j],1.e-10);sum+=q.w[j];}
        if(!gemm||n<4||sum<=1.e-8)continue;
        const double inv=1./sum;float* ww=b.rhs.data()+size_t(i)*2*K,*wp=ww+K;
        for(int j=0;j<kStepBins;++j){b.ranges[i]=std::max(b.ranges[i],std::abs(prof[i][j]));
            weight[j]=q.w[j]*inv;ww[j]=float(weight[j]);avg+=weight[j]*prof[i][j];}
        for(int j=0;j<kStepBins;++j){const double z=weight[j]*(prof[i][j]-avg);b.norms[i]+=std::abs(z);wp[j]=float(z);}
    }
    if(gemm&&n>=4){
        gemm(101,111,112,n,2*A,K,1.f,b.rhs.data(),2*K,table.pair[line][0],K,0.f,b.result.data(),M);
        gemm(101,111,112,n,A,K,1.f,b.rhs.data()+K,2*K,table.pair[line][0],K,0.f,b.result.data()+2*A,M);
        b.valid=true;
    }
    for(int i=0;i<n;++i){const auto& q=requests[i];*q.out=fit_1d_profile(prof[i].data(),q.w,line,&b,i);}
    requests.clear();
}
struct M5Plan {
    struct Ch{Fit1D step[3],line[3],base,base_line;bool step_ok=false,line_ok=false,prefer=false,alive=false;};
    Ch colors[3];
    double bmass[kStepBins]{},bvals[3][kStepBins]{};
};

inline double fit_quality(const Fit1D& ctx) noexcept {
    return detail::clamp_v(ctx.explained, 0.0, 1.0) * std::sqrt(ctx.shape);
}

inline bool compute_width_target(
    const Fit1D& anchor, const Fit1D& part1, const Fit1D& part2,
    double local_noise2, double anchor_mass_sum,
    double part1_mass_sum, double part2_mass_sum,
    double& out_target, double& out_strength
) noexcept {
    if (std::min(part1.amplitude * part2.amplitude, anchor.amplitude * part1.amplitude) <= 0.0) {
        return false;
    }
    const double width = std::sqrt(part1.width * part2.width);
    const double dc = (part1.centre - part2.centre) / 0.85;
    const double agreement = std::exp(-0.5 * dc * dc);
    const double agree_amp = (2.0 * std::fabs(part1.amplitude * part2.amplitude)) /
                             (part1.amplitude * part1.amplitude + part2.amplitude * part2.amplitude + 1e-12);
    const double denom_n = std::max(1e-9, local_noise2) * 40.0;
    const double fisher = std::max(0.0, anchor_mass_sum * anchor.amplitude * anchor.amplitude / denom_n);
    const double part_fisher = std::max(0.0, 0.5 * (
        part1_mass_sum * part1.amplitude * part1.amplitude +
        part2_mass_sum * part2.amplitude * part2.amplitude) / denom_n);
    const double lw = std::log(part1.width / part2.width);
    const double prior = 1.0 / (0.23 * 0.23 + lw * lw);
    const double anchor_fraction = fisher / (fisher + prior);
    out_target = std::exp(anchor_fraction * std::log(anchor.width) + (1.0 - anchor_fraction) * std::log(width));
    out_strength = agreement * agree_amp * std::sqrt(fit_quality(part1) * fit_quality(part2)) *
                   (0.5 + 0.5 * fit_quality(anchor)) *
                   (part_fisher / (part_fisher + 1.0));
    return true;
}

struct PatchFlow {
    int ys = 0, ye = 0, xs = 0, xe = 0;
    int ch = 0;
    std::vector<float> flux;
};

#if defined(__aarch64__) && defined(HQ_FROZEN_M1_ARITHMETIC)
inline void sensor_inverse4(const float* py, const float* px, int h, int w,
                          float sy, float sx0, float ry_out[4], float rx_out[4]) {

    if(sy>=0.f && sx0>=0.f && sy<float(2*h) && sx0<float(2*w)-3.f){
        const int r=int(sy*.5f),c=int(sx0*.5f);
        if(r+1<h && c+3<w){
            const size_t i=size_t(r)*w+c;
            uint32x4_t bits=vorrq_u32(vreinterpretq_u32_f32(vld1q_f32(py+i)),vreinterpretq_u32_f32(vld1q_f32(px+i)));
            bits=vorrq_u32(bits,vreinterpretq_u32_f32(vld1q_f32(py+i+w)));
            bits=vorrq_u32(bits,vreinterpretq_u32_f32(vld1q_f32(px+i+w)));
            if(vmaxvq_u32(vshlq_n_u32(bits,1))==0u){
                vst1q_f32(ry_out,vdupq_n_f32(sy));rx_out[0]=sx0;rx_out[1]=sx0+1.f;
                rx_out[2]=sx0+2.f;rx_out[3]=sx0+3.f;return;
            }
        }
    }
    const float32x4_t zero_v = vdupq_n_f32(0.0f);
    const float32x4_t one_v = vdupq_n_f32(1.0f);
    const float32x4_t two_v = vdupq_n_f32(2.0f);
    const float32x4_t half_v = vdupq_n_f32(0.5f);
    const float32x4_t hmax_v = vdupq_n_f32(float(h - 1));
    const float32x4_t wmax_v = vdupq_n_f32(float(w - 1));
    const float32x4_t sy_v = vdupq_n_f32(sy);
    const float sx_init[4] = {sx0, sx0 + 1.0f, sx0 + 2.0f, sx0 + 3.0f};
    const float32x4_t sx_v = vld1q_f32(sx_init);
    float32x4_t ry_v = sy_v, rx_v = sx_v;
    uint32x4_t active = vdupq_n_u32(0xFFFFFFFFu);
    const uint8x16_t byte_seq = {0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3};
    for (int k = 0; k < 5; ++k) {
        const float32x4_t y_v = vminq_f32(hmax_v, vmaxq_f32(zero_v, vmulq_f32(ry_v, half_v)));
        const float32x4_t x_v = vminq_f32(wmax_v, vmaxq_f32(zero_v, vmulq_f32(rx_v, half_v)));
        const int32x4_t r_i = vcvtq_s32_f32(y_v);
        const int32x4_t c_i = vcvtq_s32_f32(x_v);
        const float32x4_t ty = vsubq_f32(y_v, vcvtq_f32_s32(r_i));
        const float32x4_t tx = vsubq_f32(x_v, vcvtq_f32_s32(c_i));
        const float32x4_t oty = vsubq_f32(one_v, ty);
        const float32x4_t otx = vsubq_f32(one_v, tx);
        float32x4_t py00, py01, py10, py11, px00, px01, px10, px11;
        const int r_min = vminvq_s32(r_i), r_max = vmaxvq_s32(r_i);
        const int c_min = vminvq_s32(c_i), c_max = vmaxvq_s32(c_i);
        if (r_min == r_max && c_max <= c_min + 2 && c_min >= 0 && c_min + 3 < w) [[likely]] {
            const int r1 = std::min(r_min + 1, h - 1);
            const std::size_t off0 = std::size_t(r_min) * w + c_min;
            const std::size_t off1 = std::size_t(r1) * w + c_min;
            const uint32x4_t dc4 = vreinterpretq_u32_s32(vshlq_n_s32(vsubq_s32(c_i, vdupq_n_s32(c_min)), 2));
            const uint8x16_t idx0 = vaddq_u8(vreinterpretq_u8_u32(vmulq_n_u32(dc4, 0x01010101u)), byte_seq);
            const uint8x16_t idx1 = vaddq_u8(idx0, vdupq_n_u8(4));
            const uint8x16_t vy0 = vreinterpretq_u8_f32(vld1q_f32(py + off0));
            const uint8x16_t vy1 = vreinterpretq_u8_f32(vld1q_f32(py + off1));
            const uint8x16_t vx0 = vreinterpretq_u8_f32(vld1q_f32(px + off0));
            const uint8x16_t vx1 = vreinterpretq_u8_f32(vld1q_f32(px + off1));
            py00 = vreinterpretq_f32_u8(vqtbl1q_u8(vy0, idx0));
            py01 = vreinterpretq_f32_u8(vqtbl1q_u8(vy0, idx1));
            py10 = vreinterpretq_f32_u8(vqtbl1q_u8(vy1, idx0));
            py11 = vreinterpretq_f32_u8(vqtbl1q_u8(vy1, idx1));
            px00 = vreinterpretq_f32_u8(vqtbl1q_u8(vx0, idx0));
            px01 = vreinterpretq_f32_u8(vqtbl1q_u8(vx0, idx1));
            px10 = vreinterpretq_f32_u8(vqtbl1q_u8(vx1, idx0));
            px11 = vreinterpretq_f32_u8(vqtbl1q_u8(vx1, idx1));
        } else {
            int rl[4], cl[4];
            vst1q_s32(rl, r_i); vst1q_s32(cl, c_i);
            float ay00[4], ay01[4], ay10[4], ay11[4], ax00[4], ax01[4], ax10[4], ax11[4];
            for (int l = 0; l < 4; ++l) {
                const int r = rl[l], c = cl[l];
                const int r1 = std::min(r + 1, h - 1), c1 = std::min(c + 1, w - 1);
                const std::size_t i00 = std::size_t(r) * w + c, i01 = std::size_t(r) * w + c1;
                const std::size_t i10 = std::size_t(r1) * w + c, i11 = std::size_t(r1) * w + c1;
                ay00[l] = py[i00]; ay01[l] = py[i01]; ay10[l] = py[i10]; ay11[l] = py[i11];
                ax00[l] = px[i00]; ax01[l] = px[i01]; ax10[l] = px[i10]; ax11[l] = px[i11];
            }
            py00 = vld1q_f32(ay00); py01 = vld1q_f32(ay01); py10 = vld1q_f32(ay10); py11 = vld1q_f32(ay11);
            px00 = vld1q_f32(ax00); px01 = vld1q_f32(ax01); px10 = vld1q_f32(ax10); px11 = vld1q_f32(ax11);
        }
        const float32x4_t dy = vfmaq_f32(vmulq_f32(ty, vfmaq_f32(vmulq_f32(tx, py11), otx, py10)),
                                         oty, vfmaq_f32(vmulq_f32(tx, py01), otx, py00));
        const float32x4_t dx = vfmaq_f32(vmulq_f32(ty, vfmaq_f32(vmulq_f32(tx, px11), otx, px10)),
                                         oty, vfmaq_f32(vmulq_f32(tx, px01), otx, px00));
        const float32x4_t ny = vbslq_f32(active, vfmsq_f32(sy_v, two_v, dy), ry_v);
        const float32x4_t nx = vbslq_f32(active, vfmsq_f32(sx_v, two_v, dx), rx_v);
        const uint32x4_t moving=vmvnq_u32(vandq_u32(
            vceqq_u32(vreinterpretq_u32_f32(ny),vreinterpretq_u32_f32(ry_v)),
            vceqq_u32(vreinterpretq_u32_f32(nx),vreinterpretq_u32_f32(rx_v))));
        active = vandq_u32(active, moving);
        ry_v = ny; rx_v = nx;
        if (vmaxvq_u32(active) == 0) break;
    }
    vst1q_f32(ry_out, ry_v);
    vst1q_f32(rx_out, rx_v);

}
struct RsSampleRows{
    struct Sample{float x;uint32_t fc;float w,z;};
    static_assert(sizeof(Sample)==16);
    std::vector<uint32_t> row;std::vector<Sample> cells;int pitch=0;
    void build(int h,int w,const uint64_t* bits,int words,const float* m0,const float* m1,const float* m2,
               const float* z0,const float* z1,const float* z2){
        pitch=words+1;row.resize(size_t(h)*pitch);cells.reserve(size_t(h)*w/3);
        const float* m[]={m0,m1,m2},*z[]={z0,z1,z2};
        for(int y=0;y<h;++y){
            for(int g=0;g<words;++g){row[size_t(y)*pitch+g]=uint32_t(cells.size());
                auto word=bits[size_t(y)*words+g];while(word){
                    int x=64*g+__builtin_ctzll(word);word&=word-1u;
                    auto j=(size_t(y)*w+x)*3;
                    for(int f=0;f<3;++f)for(int c=0;c<3;++c)if(m[f][j+c]>0.f)
                        cells.push_back({float(x),unsigned(3*f+c),m[f][j+c],z[f][j+c]});
                }
            }
            row[size_t(y)*pitch+words]=uint32_t(cells.size());
        }
    }
    static inline float32x4_t cos2_f32(float32x4_t v) noexcept {
        const float32x4_t s = vmulq_f32(v, v);
        float32x4_t c = vdupq_n_f32(2.4801587e-5f);
        c = vfmsq_f32(vdupq_n_f32(1.3888889e-3f), s, c);
        c = vfmsq_f32(vdupq_n_f32(4.1666668e-2f), s, c);
        c = vfmsq_f32(vdupq_n_f32(0.5f), s, c);
        c = vfmsq_f32(vdupq_n_f32(1.0f), s, c);
        return vmulq_f32(c, c);
    }
    void histogram(const Proposal& pr,int sy,int ey,int sx,int ex,int oy,int ox,F2Hist& out,M5ColHist& cv)const{
        float32x2_t step[9][kStepBins]{};
        float32x2_t col[6][kColBins];
        for(int fc=0;fc<6;++fc)for(int b=0;b<kColBins;++b)col[fc][b]=float32x2_t{float(cv.w[fc/3][b][fc%3]),float(cv.z[fc/3][b][fc%3])};
        // Exact conservative row/col bounds for the rotated box |t|<11.5, |d|<=8.125 (1x-px)
        const float an_x=std::fabs(pr.nx),an_y=std::fabs(pr.ny);
        const int dy_lim=int(std::ceil(4.f*(8.5f*an_y+11.75f*an_x+0.25f)));
        const int y_lo=std::max(sy,oy-dy_lim),y_hi=std::min(ey,oy+dy_lim+1);
        const float dx_min_all=float(sx-ox)*0.25f,dx_max_all=float(ex-1-ox)*0.25f;
        const float32x4_t k_a = vdupq_n_f32(float(kPi / 21.0));
        const float32x4_t k_b = vdupq_n_f32(float(kPi / 23.0));
        const float32x4_t ox_v = vdupq_n_f32(float(ox));
        for(int y=y_lo;y<y_hi;++y){
            const float dy=float(y-oy)*.25f,dyx=dy*pr.nx,dyz=dy*pr.ny;
            float dxl=dx_min_all,dxh=dx_max_all;
            if(an_y>1e-4f){
                float a=(dyx-11.75f)/pr.ny,b=(dyx+11.75f)/pr.ny;
                if(a>b)std::swap(a,b);
                dxl=std::max(dxl,a);dxh=std::min(dxh,b);
            }else if(std::fabs(dyx)>11.8f)continue;
            if(an_x>1e-4f){
                float a=(-8.5f-dyz)/pr.nx,b=(8.5f-dyz)/pr.nx;
                if(a>b)std::swap(a,b);
                dxl=std::max(dxl,a);dxh=std::min(dxh,b);
            }else if(std::fabs(dyz)>8.55f)continue;
            if(dxl>dxh)continue;
            const int rsx=std::max(sx,ox+int(std::floor(4.f*dxl))-1);
            const int rex=std::min(ex,ox+int(std::ceil(4.f*dxh))+2);
            if(rsx>=rex)continue;
            const uint32_t* p=row.data()+size_t(y)*pitch;
            unsigned i=p[rsx>>6],end=p[((rex-1)>>6)+1];
            while(i<end&&cells[i].x<rsx)++i;while(i<end&&cells[end-1].x>=rex)--end;
            const float32x4_t dyx_v = vdupq_n_f32(dyx), dyz_v = vdupq_n_f32(dyz);
            for(;i+4<=end;i+=4){
                const auto v = vld4q_u32(reinterpret_cast<const uint32_t*>(cells.data()+i));
                const auto x = vreinterpretq_f32_u32(v.val[0]);
                const auto fc = v.val[1];
                const auto wf = vreinterpretq_f32_u32(v.val[2]);
                const auto zf = vreinterpretq_f32_u32(v.val[3]);
                const auto dx = vmulq_n_f32(vsubq_f32(x, ox_v), 0.25f);
                const auto t = vfmsq_n_f32(dyx_v, dx, pr.ny);
                const auto d = vfmaq_n_f32(dyz_v, dx, pr.nx);
                const auto ai = vcvtnq_s32_f32(vmulq_n_f32(vaddq_f32(d, vdupq_n_f32(6.f)), 4.f));
                const auto bi = vcvtnq_s32_f32(vmulq_n_f32(vaddq_f32(d, vdupq_n_f32(8.f)), 4.f));
                const auto at = vabsq_f32(t);
                const auto av = vandq_u32(vcltq_f32(at, vdupq_n_f32(10.5f)), vcltq_u32(vreinterpretq_u32_s32(ai), vdupq_n_u32(unsigned(kStepBins))));
                const auto bv = vandq_u32(vandq_u32(vcltq_f32(at, vdupq_n_f32(11.5f)), vcltq_u32(vreinterpretq_u32_s32(bi), vdupq_n_u32(unsigned(kColBins)))), vcltq_u32(fc, vdupq_n_u32(6u)));
                if(!vmaxvq_u32(vorrq_u32(av, bv)))continue;
                alignas(16) uint32_t fc_u[4], av_u[4], bv_u[4];
                alignas(16) int32_t ai_s[4], bi_s[4];
                vst1q_u32(fc_u, fc); vst1q_u32(av_u, av); vst1q_u32(bv_u, bv);
                vst1q_s32(ai_s, ai); vst1q_s32(bi_s, bi);
                if(vmaxvq_u32(av)){
                    const auto wa = cos2_f32(vmulq_f32(t, k_a));
                    const auto ww = vmulq_f32(wa, wf), wz = vmulq_f32(wa, zf);
                    alignas(16) float ww_a[4], wz_a[4];
                    vst1q_f32(ww_a, ww); vst1q_f32(wz_a, wz);
                    for(int l=0;l<4;++l)if(av_u[l]){
                        step[fc_u[l]][ai_s[l]] = vadd_f32(step[fc_u[l]][ai_s[l]], float32x2_t{ww_a[l], wz_a[l]});
                    }
                }
                if(vmaxvq_u32(bv)){
                    const auto wb = cos2_f32(vmulq_f32(t, k_b));
                    const auto ww = vmulq_f32(wb, wf), wz = vmulq_f32(wb, zf);
                    alignas(16) float ww_b[4], wz_b[4];
                    vst1q_f32(ww_b, ww); vst1q_f32(wz_b, wz);
                    for(int l=0;l<4;++l)if(bv_u[l]){
                        col[fc_u[l]][bi_s[l]] = vadd_f32(col[fc_u[l]][bi_s[l]], float32x2_t{ww_b[l], wz_b[l]});
                    }
                }
            }
            for(;i<end;++i){const auto& z=cells[i];float dx=(z.x-float(ox))*.25f;
                const float t=-dx*pr.ny+dy*pr.nx,d=dx*pr.nx+dy*pr.ny;
                const int a=int(std::rint((d+6.f)*4.f)),b=int(std::rint((d+8.f)*4.f));
                const float32x2_t vs{z.w,z.z};
                if(std::abs(t)<10.5f&&unsigned(a)<kStepBins){
                    const float u=float(kPi/21.)*t,s=u*u;
                    const float c=1.f-s*(.5f-s*(4.1666668e-2f-s*(1.3888889e-3f-s*2.4801587e-5f)));
                    step[z.fc][a]=vfma_n_f32(step[z.fc][a],vs,c*c);
                }
                if(z.fc<6&&std::abs(t)<11.5f&&unsigned(b)<kColBins){
                    const float u=float(kPi/23.)*t,s=u*u;
                    const float c=1.f-s*(.5f-s*(4.1666668e-2f-s*(1.3888889e-3f-s*2.4801587e-5f)));
                    col[z.fc][b]=vfma_n_f32(col[z.fc][b],vs,c*c);
                }
            }
        }
        for(int fc=0;fc<9;++fc)for(int b=0;b<kStepBins;++b){
            out.mass[fc/3][fc%3][b]=double(step[fc][b][0]);out.vals[fc/3][fc%3][b]=double(step[fc][b][1]);}
        for(int fc=0;fc<6;++fc)for(int b=0;b<kColBins;++b){
            cv.w[fc/3][b][fc%3]=double(col[fc][b][0]);cv.z[fc/3][b][fc%3]=double(col[fc][b][1]);}
    }
};
#endif

#if defined(__aarch64__) && defined(HQ_FROZEN_M1_ARITHMETIC)
struct NsBayerHist {
    int W=0,phase[4]{-1,-1,-1,-1};bool certified=false;
    // One row per actual 1x cell. Empty shutters contribute exactly +0.
    // A negative zero observation is kept in the original branch (it can
    // affect the sign of a sparse, subnormal-valued histogram sum).
    struct Cell{float w0,z0,w1,z1,w2,z2;};std::vector<Cell> obs;
    void init(int h,int w,const float* m0,const float* m1,const float* m2,const float* z0,const float* z1,const float* z2){
        W=w;obs.resize(size_t(h)*w);
        const float* mm[]={m0,m1,m2},*zz[]={z0,z1,z2};
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            auto i=size_t(y)*w+x;float q[6]{};int& c=phase[(y&1)*2+(x&1)];
            for(int f=0;f<3;++f)for(int k=0;k<3;++k){float m=mm[f][3*i+k];if(!std::isfinite(m)||m<0.f)return;if(m==0.f)continue;
                float z=zz[f][3*i+k];
                if(!std::isfinite(z)||(std::bit_cast<uint32_t>(z)==0x80000000u))return;
                if(c==-1)c=k;else if(c!=k)return;q[2*f]=m;q[2*f+1]=z;
            }
            std::memcpy(&obs[i],q,sizeof(q));
        }
        for(int& c:phase)if(c<0)c=0;
        certified=true;
    }
    using A=float64x2_t;
    static inline A cos2(A z){
        const auto s=z*z;
        auto c=1.-s*(.5-s*(4.1666666666666664e-2-s*(1.3888888888888889e-3-s*(2.4801587301587302e-5-s*(2.7557319223985893e-7-s*2.0876756987868099e-9)))));
        return c*c;
    }
    void run(const Proposal& pr,int syq,int eyq,int sxq,int exq,F2Hist& h,M5ColHist& col)const{
        A accum[3][kStepBins][3]{},colour[3][kColBins][2]{};
        for(int c=0;c<3;++c)for(int j=0;j<kColBins;++j)for(int f=0;f<2;++f)colour[c][j][f]=A{col.w[f][j][c],col.z[f][j][c]};
        const int y0=(syq+3)/4,ye=(eyq+3)/4,x0=(sxq+3)/4,xe=(exq+3)/4;
        const float an_x=std::fabs(pr.nx),an_y=std::fabs(pr.ny);
        const int dy_lim=int(std::ceil(8.5f*an_y+11.75f*an_x+0.5f));
        const int ry0=std::max(y0,pr.y-dy_lim),rye=std::min(ye,pr.y+dy_lim+1);
        for(int y=ry0;y<rye;++y){
            const float dy=float(y-pr.y),dyx=dy*pr.nx,dyy=dy*pr.ny;
            float dxl=float(x0-pr.x),dxh=float(xe-1-pr.x);
            if(an_y>1e-4f){
                float a=(dyx-11.75f)/pr.ny,b=(dyx+11.75f)/pr.ny;
                if(a>b)std::swap(a,b);
                dxl=std::max(dxl,a);dxh=std::min(dxh,b);
            }else if(std::fabs(dyx)>11.8f)continue;
            if(an_x>1e-4f){
                float a=(-8.5f-dyy)/pr.nx,b=(8.5f-dyy)/pr.nx;
                if(a>b)std::swap(a,b);
                dxl=std::max(dxl,a);dxh=std::min(dxh,b);
            }else if(std::fabs(dyy)>8.55f)continue;
            if(dxl>dxh)continue;
            const int rx0=std::max(x0,pr.x+int(std::floor(dxl))-1);
            const int rxe=std::min(xe,pr.x+int(std::ceil(dxh))+2);
            if(rx0>=rxe)continue;
            const Cell* row=obs.data()+size_t(y)*W;
            const int* par=phase+(y&1)*2;int x=rx0;
            auto add=[&](const Cell& v,int c,int s,double ws,int b,double wc){
                const auto a=vcvt_f64_f32(float32x2_t{v.w0,v.z0}),d=vcvt_f64_f32(float32x2_t{v.w1,v.z1});
                if(unsigned(s)<kStepBins){
                    const auto e=vcvt_f64_f32(float32x2_t{v.w2,v.z2});auto* z=accum[c][s];
                    z[0]=vfmaq_n_f64(z[0],a,ws);z[1]=vfmaq_n_f64(z[1],d,ws);z[2]=vfmaq_n_f64(z[2],e,ws);
                }
                if(unsigned(b)<kColBins){auto* z=colour[c][b];z[0]=vfmaq_n_f64(z[0],a,wc);z[1]=vfmaq_n_f64(z[1],d,wc);}
            };
            for(;x+4<=rxe;x+=4){
                const float32x4_t dx=vcvtq_f32_s32(int32x4_t{x-pr.x,x+1-pr.x,x+2-pr.x,x+3-pr.x});
                const auto t=vfmsq_n_f32(vdupq_n_f32(dyx),dx,pr.ny),d=vfmaq_n_f32(vdupq_n_f32(dyy),dx,pr.nx);
                auto s=vcvtnq_s32_f32((d+6.f)*4.f),b=vcvtnq_s32_f32((d+8.f)*4.f);s=vbslq_s32(vabsq_f32(t)<10.5f,s,vdupq_n_s32(-1));b=vbslq_s32(vabsq_f32(t)<11.5f,b,vdupq_n_s32(-1));
                if(!vmaxvq_u32((vreinterpretq_u32_s32(s)<unsigned(kStepBins))|(vreinterpretq_u32_s32(b)<unsigned(kColBins))))continue;
                const auto u=t*float(kPi/21.);
                auto ws=vcombine_f32(vcvt_f32_f64(cos2(vcvt_f64_f32(vget_low_f32(u)))),vcvt_f32_f64(cos2(vcvt_high_f64_f32(u))));
                const auto cw0=cos2(vcvt_f64_f32(vget_low_f32(t))*(kPi/23.)),cw1=cos2(vcvt_high_f64_f32(t)*(kPi/23.));
                add(row[x],par[x&1],s[0],double(ws[0]),b[0],cw0[0]);
                add(row[x+1],par[(x+1)&1],s[1],double(ws[1]),b[1],cw0[1]);
                add(row[x+2],par[x&1],s[2],double(ws[2]),b[2],cw1[0]);
                add(row[x+3],par[(x+1)&1],s[3],double(ws[3]),b[3],cw1[1]);
            }
            for(;x<rxe;++x){const float dx=float(x-pr.x),t=-dx*pr.ny+dy*pr.nx,d=dx*pr.nx+dy*pr.ny;
                int s=std::abs(t)<10.5f?int(std::rint((d+6.f)*4.f)):-1,b=std::abs(t)<11.5f?int(std::rint((d+8.f)*4.f)):-1;
                add(row[x],par[x&1],s,double(float(cos2_half_pi_d(double(float(kPi/21.)*t)))),b,cos2_half_pi_d(double(t)*(kPi/23.)));}
        }
        for(int c=0;c<3;++c)for(int j=0;j<kStepBins;++j)for(int f=0;f<3;++f){auto v=accum[c][j][f];h.mass[f][c][j]=v[0];h.vals[f][c][j]=v[1];}
        for(int c=0;c<3;++c)for(int j=0;j<kColBins;++j)for(int f=0;f<2;++f){auto v=colour[c][j][f];col.w[f][j][c]=v[0];col.z[f][j][c]=v[1];}
    }
};
#endif

// Step 1: sharp_physical.sharpen(..., ridges=True)
inline void run_step1_sharp_physical(
    const float* __restrict base, int Ho, int Wo, int scale,
    const float* __restrict m0, const float* __restrict m1, const float* __restrict m2,
    const float* __restrict z0, const float* __restrict z1, const float* __restrict z2,
    const uint64_t* __restrict nz_bits_all, int qwords,
    int Hq, int Wq, const double noise2[3], const std::vector<Proposal>& centres,
    float* __restrict sharp_out, float* __restrict shape_conf_out,
    size_t& out_fits, size_t& out_ridges, int inner_threads = 1,
    double read_var = 0.0, double shot_gain = 0.0,bool ff_native_input=false,std::vector<M5ColHist>* joint_hist=nullptr
) {
    const size_t no3 = size_t(Ho) * size_t(Wo) * 3u;
    std::vector<float> weight(no3, 0.0f);

    const int r_q = 12 * kQ;    // 48
    const int r_o = 12 * scale; // 12 or 24

    const size_t n_prop = centres.size();
    std::vector<std::array<PatchFlow, 3>> prop_flows(n_prop);
    std::vector<uint8_t> prop_mask(n_prop, 0u);
    std::vector<uint8_t> prop_ridge_cnt(n_prop, 0u);

#if defined(__aarch64__) && defined(HQ_FROZEN_M1_ARITHMETIC)
    RsSampleRows rsrows;
    NsBayerHist native_scan;
    if(ff_native_input && joint_hist)native_scan.init(Hq/4,Wq/4,m0,m1,m2,z0,z1,z2);

    if(!ff_native_input&&joint_hist&&n_prop)rsrows.build(Hq,Wq,nz_bits_all,qwords,m0,m1,m2,z0,z1,z2);
#endif
    auto eval_prop_range = [&](size_t p0, size_t p1) {
        std::vector<float> do_patch, field_patch;
        F2Batch f2batch;size_t ns_cert_no=0;
        std::vector<F2Hist> f2hist;
        for(size_t batch0=p0;batch0<p1;batch0+=24){
        size_t batch1=std::min(p1,batch0+24);
        f2hist.assign(batch1-batch0,{});
        for (size_t pi = batch0; pi < batch1; ++pi) {
            const auto& pr = centres[pi];
            // 1. Single-pass Q=4 patch histogramming scanning only non-empty sites via 64-bit bitset
            const int iy_q = pr.y * kQ;
            const int ix_q = pr.x * kQ;
            const int ysq = std::max(0, iy_q - r_q), yeq = std::min(Hq, iy_q + r_q + 1);
            const int xsq = std::max(0, ix_q - r_q), xeq = std::min(Wq, ix_q + r_q + 1);
            const int w_beg = xsq >> 6;
            const int w_end = (xeq - 1) >> 6;
            const uint64_t lo_mask = ~uint64_t(0) << (xsq & 63);
            const uint64_t hi_mask = (xeq & 63) ? ((uint64_t(1) << (xeq & 63)) - 1u) : ~uint64_t(0);

            auto &f_mass=f2hist[pi-batch0].mass,&f_vals=f2hist[pi-batch0].vals;
#if defined(__aarch64__) && defined(HQ_FROZEN_M1_ARITHMETIC)
            if(native_scan.certified){
                native_scan.run(pr,ysq,yeq,xsq,xeq,f2hist[pi-batch0],(*joint_hist)[pi]);
                continue;
            }
            if(!rsrows.row.empty()){
                rsrows.histogram(pr,ysq,yeq,xsq,xeq,iy_q,ix_q,f2hist[pi-batch0],(*joint_hist)[pi]);
                continue;
            }
#endif
            const float inv_q = 1.0f / float(kQ);
            for (int py = ysq; py < yeq; ++py) {
                const float dy = float(py - iy_q) * inv_q;
                const uint64_t* __restrict rbits = nz_bits_all + size_t(py) * size_t(qwords);
                const size_t row_q3 = size_t(py) * size_t(Wq) * 3u;
                for (int wi = w_beg; wi <= w_end; ++wi) {
                    uint64_t word = rbits[wi];
                    if (wi == w_beg) word &= lo_mask;
                    if (wi == w_end) word &= hi_mask;
                    while (word != 0u) {
                        const int bit = __builtin_ctzll(word);
                        word &= (word - 1u);
                        const int px = (wi << 6) + bit;
                        const float dx = float(px - ix_q) * inv_q;
                        const float t = -dx * pr.ny + dy * pr.nx;
                        const float d = dx * pr.nx + dy * pr.ny;
                        const size_t idx=ff_native_input?(size_t(py/4)*(Wq/4)+px/4)*3:row_q3+size_t(px)*3u;
                        if(joint_hist && std::fabs(t)<11.5f){
                            const int j=int(std::rint((d+8.f)*4.f));
                            if(unsigned(j)<unsigned(kColBins)){
                                const double cw=cos2_half_pi_d(double(t)*(kPi/23.));
                                auto& hc=(*joint_hist)[pi];
                                for(int c=0;c<3;++c){
                                    if(m0[idx+c]>0.f){hc.w[0][j][c]+=cw*double(m0[idx+c]);hc.z[0][j][c]+=cw*double(z0[idx+c]);}
                                    if(m1[idx+c]>0.f){hc.w[1][j][c]+=cw*double(m1[idx+c]);hc.z[1][j][c]+=cw*double(z1[idx+c]);}
                                }
                            }
                        }
                        if (std::fabs(t) >= 10.5f) continue;

                        const int loc = int(std::rint((d + 6.0f) * 4.0f));
                        if (unsigned(loc) >= unsigned(kStepBins)) continue;
                        const double wt = double( float(cos2_half_pi_d(double(float(kPi / 21.0) * t))) );

                        for (int c = 0; c < 3; ++c) {
                            const float mk0 = m0[idx + c], mk1 = m1[idx + c], mk2 = m2[idx + c];
                            if (mk0 > 0.0f) { f_mass[0][c][loc] += wt * double(mk0); f_vals[0][c][loc] += wt * double(z0[idx + c]); }
                            if (mk1 > 0.0f) { f_mass[1][c][loc] += wt * double(mk1); f_vals[1][c][loc] += wt * double(z1[idx + c]); }
                            if (mk2 > 0.0f) { f_mass[2][c][loc] += wt * double(mk2); f_vals[2][c][loc] += wt * double(z2[idx + c]); }
                        }
                    }
                }
            }

        }
        f2batch.prepare(f2hist);
        std::vector<M5Plan> plan(batch1-batch0);std::vector<M5StepQuery> query[2];F2Batch fb40;
        for(size_t pi=batch0;pi<batch1;++pi){
            size_t j=pi-batch0;const int f2id=int(j)*6;const auto& pr=centres[pi];const auto& h=f2hist[j];
            for(int c=0;c<3;++c){auto& v=plan[j].colors[c];
                double prof[2][kStepBins];
                auto donor=[&](int f){for(int b=0;b<kStepBins;++b)prof[f][b]=h.vals[f][c][b]/std::max(h.mass[f][c][b],1e-10);
                    v.step[f]=fit_1d_profile(prof[f],h.mass[f][c],false,&f2batch,f2id+3*f+c);};
                double m0sum=-1.,m1sum=0.;
                auto possible=[&](const Fit1D& u,const Fit1D& v){
                    if(!(u.amplitude*v.amplitude>0.0))return false;
                    const double dc=(u.centre-v.centre)/.85;
                    const double agree=(2.0*std::fabs(u.amplitude*v.amplitude))/
                        (u.amplitude*u.amplitude+v.amplitude*v.amplitude+1e-12);
                    const double upper=(std::exp(-.5*dc*dc)*agree)*std::sqrt(fit_quality(u)*fit_quality(v));
                    if(upper*double(pr.coh)<=.01)return false;
                    if(m0sum<0.){m0sum=0.;for(int j=0;j<kStepBins;++j){m0sum+=h.mass[0][c][j];m1sum+=h.mass[1][c][j];}}
                    // local_noise2 >= noise2[c]. The two remaining fit-quality
                    // factors in the final transport probability are <= 1.
                    const double fisher=.5*(m0sum*u.amplitude*u.amplitude+m1sum*v.amplitude*v.amplitude)/
                        (std::max(1.e-9,noise2[c])*40.);
                    return !(upper*(fisher/(fisher+1.))*double(pr.coh)<=.01);
                };

                donor(0);if(!v.step[0].valid)continue;
                v.line[0]=fit_1d_profile(prof[0],h.mass[0][c],true,&f2batch,f2id+c);
                v.prefer=v.line[0].explained-v.step[0].explained>.07;
                if(ff_native_input) {
                    // For amplitudes a,b same sign, t=abs(b/a), M=max(m0,m1),
                    // B=M*a*a/(2*noise*40).  Agreement times the two-fold
                    // Fisher gate is <= 2*t*B/(1+B*(1+t*t)).
                    // Its maximum over an arbitrary partner is sqrt(B/(1+B)).
                    // Other coherence/quality multipliers are <=1 for valid fits.
                    if(f2batch.valid){m0sum=f2batch.native_mass[f2id+c];m1sum=f2batch.native_mass[f2id+3+c];}
                    else{m0sum=0.;for(int k=0;k<kStepBins;++k){m0sum+=h.mass[0][c][k];m1sum+=h.mass[1][c][k];}}
                    const double nm=std::max(m0sum,m1sum);
                    const double inv=1./(2.*std::max(1.e-9,noise2[c])*40.);
                    auto can=[&](const Fit1D& u){
                        const double z=nm*std::abs(u.amplitude)*std::abs(u.amplitude)*inv;
                        if(!std::isfinite(z))return true;
                        // Square twice: all factors are nonnegative. Outward
                        // rounding margin exceeds the error of both products
                        // and H4's gate evaluation. Singular inputs fall back.
                        const double r=double(pr.coh)*pr.coh*detail::clamp_v(u.explained,0.,1.)*(z/(1.+z));
                        return !(r*r*u.shape*(1.+0x1p-37)+0x1p-90 <1.e-8);
                    };
                    if(!can(v.step[0])&&!(v.prefer&&can(v.line[0]))){++ns_cert_no;continue;}
                }
                donor(1);if(!v.step[1].valid)continue;
                v.step_ok=possible(v.step[0],v.step[1]);
                if(v.prefer){v.line[1]=fit_1d_profile(prof[1],h.mass[1][c],true,&f2batch,f2id+3+c);
                    v.prefer=v.line[1].explained-v.step[1].explained>.07;v.line_ok=v.prefer&&possible(v.line[0],v.line[1]);}
                if(!v.step_ok&&!v.line_ok)continue;
                v.alive=true;query[0].push_back({h.mass[2][c],h.vals[2][c],&v.step[2]});
                if(v.prefer)query[1].push_back({h.mass[2][c],h.vals[2][c],&v.line[2]});
            }
        }
        for(int line=0;line<2;++line)m5_step_queries(query[line],line!=0,fb40);
        for(size_t pi=batch0;pi<batch1;++pi){size_t j=pi-batch0;bool need=false;
            for(auto& v:plan[j].colors){if(!v.alive)continue;
                v.step_ok=v.step_ok&&v.step[0].amplitude*v.step[2].amplitude>0.;
                if(v.prefer){v.prefer=v.line[2].explained-v.step[2].explained>0.;
                    v.line_ok=v.line_ok&&v.prefer&&v.line[0].amplitude*v.line[2].amplitude>0.;}
                v.alive=v.step[2].valid&&(v.step_ok||v.line_ok);need|=v.alive;
            }
            if(!need)continue;
            const auto& pr=centres[pi];auto& b_mass=plan[j].bmass;auto& b_vals=plan[j].bvals;
            // 2. Output-grid patch geometry & base histogramming
            const int iy_o = pr.y * scale;
            const int ix_o = pr.x * scale;
            const int yso = std::max(0, iy_o - r_o), yeo = std::min(Ho, iy_o + r_o + 1);
            const int xso = std::max(0, ix_o - r_o), xeo = std::min(Wo, ix_o + r_o + 1);
            const int ph = yeo - yso, pw = xeo - xso;
            auto base_hist=[&](){
            const float inv_s = 1.0f / float(scale);
            for (int ry = 0; ry < ph; ++ry) {
                const float dy = float((yso + ry) - iy_o) * inv_s;
                const float* __restrict brow = base + size_t(yso + ry) * size_t(Wo) * 3u;
                for (int rx = 0; rx < pw; ++rx) {
                    const float dx = float((xso + rx) - ix_o) * inv_s;
                    const float d = dx * pr.nx + dy * pr.ny;
                    const float t = -dx * pr.ny + dy * pr.nx;
                    const bool in_t = (std::fabs(t) < 10.5f);
                    const float ct2 = in_t ? float(cos2_half_pi_d(double(float(kPi / 21.0) * t))) : 0.0f;
                    const int loc = int(std::rint((d + 6.0f) * 4.0f));
                    if (in_t && unsigned(loc) < unsigned(kStepBins)) {
                        const double w = double(ct2);
                        b_mass[loc] += w;
                        const float* bp = brow + size_t(xso + rx) * 3u;
                        b_vals[0][loc] += w * double(bp[0]);
                        b_vals[1][loc] += w * double(bp[1]);
                        b_vals[2][loc] += w * double(bp[2]);
                    }
                }
            }

            };

            base_hist();
            for(int c=0;c<3;++c){auto& v=plan[j].colors[c];if(!v.alive)continue;
                query[0].push_back({b_mass,b_vals[c],&v.base});
                if(v.prefer)query[1].push_back({b_mass,b_vals[c],&v.base_line});
            }
        }
        for(int line=0;line<2;++line)m5_step_queries(query[line],line!=0,fb40);
        for(size_t pi=batch0;pi<batch1;++pi){
            const auto& pr=centres[pi];const auto& vplan=plan[pi-batch0];
            auto &f_mass=f2hist[pi-batch0].mass,&f_vals=f2hist[pi-batch0].vals;
            // 2. Output-grid patch geometry & base histogramming
            const int iy_o = pr.y * scale;
            const int ix_o = pr.x * scale;
            const int yso = std::max(0, iy_o - r_o), yeo = std::min(Ho, iy_o + r_o + 1);
            const int xso = std::max(0, ix_o - r_o), xeo = std::min(Wo, ix_o + r_o + 1);
            const int ph = yeo - yso, pw = xeo - xso;
            const size_t psz = size_t(ph) * size_t(pw);
            bool have_field=false;
            auto transport_field=[&](){
                do_patch.resize(psz);field_patch.resize(psz);
            const float inv_s = 1.0f / float(scale);
            for (int ry = 0; ry < ph; ++ry) {
                const float dy = float((yso + ry) - iy_o) * inv_s;
                for (int rx = 0; rx < pw; ++rx) {
                    const float dx = float((xso + rx) - ix_o) * inv_s;
                    const float d = dx * pr.nx + dy * pr.ny;
                    const float t = -dx * pr.ny + dy * pr.nx;
                    const size_t p = size_t(ry) * size_t(pw) + size_t(rx);
                    do_patch[p] = d;
                    const bool in_t = (std::fabs(t) < 10.5f);
                    const float ct2 = in_t ? float(cos2_half_pi_d(double(float(kPi / 21.0) * t))) : 0.0f;
                    if (in_t && std::fabs(d) < 6.0f) {
                        field_patch[p] = ct2 * float(cos2_half_pi_d(double(float(kPi / 12.0) * d)));
                    } else {
                        field_patch[p] = 0.0f;
                    }
                }
            }
            };


            uint8_t mask_c=0u,ridges_c=0u;
            for(int c=0;c<3;++c){
                const auto& vch=vplan.colors[c];
                if(!vch.alive||!vch.base.valid)continue;
                const bool use_line=vch.prefer&&vch.base_line.explained>vch.base.explained;
                if(!(use_line?vch.line_ok:vch.step_ok))continue;
                const auto& f_line=vch.line;const auto& f_step=vch.step;
                const auto& b_step=vch.base;const auto& b_line=vch.base_line;
                const Fit1D& bv = use_line ? b_line : b_step;
                const Fit1D& u = use_line ? f_line[0] : f_step[0];
                const Fit1D& v = use_line ? f_line[1] : f_step[1];
                const Fit1D& a = use_line ? f_line[2] : f_step[2];

                if (std::fabs(bv.amplitude) < 1e-5 || bv.amplitude * a.amplitude <= 0.0) continue;

                double mass0_sum = 0.0, mass1_sum = 0.0, mass2_sum = 0.0, val_all_sum = 0.0;
                for (int b = 0; b < kStepBins; ++b) {
                    mass0_sum += f_mass[0][c][b];
                    mass1_sum += f_mass[1][c][b];
                    mass2_sum += f_mass[2][c][b];
                    val_all_sum += f_vals[0][c][b] + f_vals[1][c][b] + f_vals[2][c][b];
                }
                const double local_mean = std::max(0.0, val_all_sum / std::max(1e-10, mass0_sum + mass1_sum + mass2_sum));
                const double local_noise2 = std::max(noise2[c], read_var + shot_gain * local_mean);

                double target_w = 0.0, prob = 0.0;
                if (!compute_width_target(a, u, v, local_noise2, mass2_sum, mass0_sum, mass1_sum, target_w, prob)) continue;
                prob *= fit_quality(bv) * double(pr.coh);
                if (prob <= 0.01) continue;

                if(!have_field){transport_field();have_field=true;}
                mask_c |= uint8_t(1u << c);
                if (use_line) ++ridges_c;

                PatchFlow& pf = prop_flows[pi][size_t(c)];
                pf.ys = yso; pf.ye = yeo; pf.xs = xso; pf.xe = xeo; pf.ch = c;
                pf.flux.assign(2u * psz, 0.0f);

                const double centre = bv.centre;
                const double bw = bv.width;
                const double ratio = use_line ? (bw / target_w) : 1.0;
                const double cap = use_line ? std::max(1.0, ratio) : 1.0;
                const double amp = bv.amplitude;
                const double inv_amp = 1.0 / amp;
                const double low = bv.low;
                const float prob_f = float(prob);
#if defined(__aarch64__) && defined(__ARM_NEON)
                auto exp_neg4 = [](float32x4_t x) noexcept -> float32x4_t {
                    const float32x4_t xc = vminq_f32(vmaxq_f32(x, vdupq_n_f32(0.f)), vdupq_n_f32(80.f));
                    const float32x4_t xf = vnegq_f32(xc);
                    const int32x4_t ki = vcvtq_s32_f32(vfmaq_n_f32(vdupq_n_f32(-0.5f), xf, 1.4426950408889634f));
                    const float32x4_t kf = vcvtq_f32_s32(ki);
                    const float32x4_t r = vfmsq_n_f32(vfmsq_n_f32(xf, kf, 0.693145751953125f), kf, 1.4286067653301870e-6f);
                    float32x4_t p = vdupq_n_f32(0.00138888889f);
                    p = vfmaq_f32(vdupq_n_f32(0.00833333333f), p, r);
                    p = vfmaq_f32(vdupq_n_f32(0.0416666667f), p, r);
                    p = vfmaq_f32(vdupq_n_f32(0.166666667f), p, r);
                    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
                    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
                    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
                    const float32x4_t sc = vreinterpretq_f32_u32(vshlq_n_u32(vreinterpretq_u32_s32(vaddq_s32(ki, vdupq_n_s32(127))), 23));
                    return vmulq_f32(p, sc);
                };
                auto ncdf4 = [&](float32x4_t u) noexcept -> float32x4_t {
                    const float32x4_t x = vmulq_n_f32(vabsq_f32(u), 0.7071067811865475f);
                    const float32x4_t t = vdivq_f32(vdupq_n_f32(1.f), vfmaq_n_f32(vdupq_n_f32(1.f), x, 0.3275911f));
                    float32x4_t poly = vdupq_n_f32(1.061405429f);
                    poly = vfmaq_f32(vdupq_n_f32(-1.453152027f), poly, t);
                    poly = vfmaq_f32(vdupq_n_f32(1.421413741f), poly, t);
                    poly = vfmaq_f32(vdupq_n_f32(-0.284496736f), poly, t);
                    poly = vfmaq_f32(vdupq_n_f32(0.254829592f), poly, t);
                    const float32x4_t half_erfc = vmulq_n_f32(vmulq_f32(vmulq_f32(poly, t), exp_neg4(vmulq_f32(x, x))), 0.5f);
                    return vbslq_f32(vcgeq_f32(u, vdupq_n_f32(0.f)), vsubq_f32(vdupq_n_f32(1.f), half_erfc), half_erfc);
                };
                const float32x4_t v_prob = vdupq_n_f32(prob_f);
                const float32x4_t v_ctr = vdupq_n_f32(float(centre));
                const float32x4_t v_ibw = vdupq_n_f32(float(1.0 / bw));
                const float32x4_t v_itw = vdupq_n_f32(float(1.0 / target_w));
                const float32x4_t v_rat = vdupq_n_f32(float(ratio));
                const float32x4_t v_cap = vdupq_n_f32(float(cap));
                const float32x4_t v_amp = vdupq_n_f32(float(amp));
                const float32x4_t v_iamp = vdupq_n_f32(float(inv_amp));
                const float32x4_t v_low = vdupq_n_f32(float(low));
                const float32x4_t v_zero = vdupq_n_f32(0.f);
                const float32x4_t v_eps = vdupq_n_f32(1e-8f);
#endif

                for (int ry = 0; ry < ph; ++ry) {
                    const float* __restrict brow = base + size_t(yso + ry) * size_t(Wo) * 3u;
                    int rx = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
                    for (; rx + 4 <= pw; rx += 4) {
                        const size_t p = size_t(ry) * size_t(pw) + size_t(rx);
                        const float32x4_t pw_v = vmulq_f32(vld1q_f32(field_patch.data() + p), v_prob);
                        vst1q_f32(pf.flux.data() + psz + p, pw_v);
                        const uint32x4_t active = vcgtq_f32(pw_v, v_zero);
                        if (!vmaxvq_u32(active)) continue;
                        const float32x4_t dv = vsubq_f32(vld1q_f32(do_patch.data() + p), v_ctr);
                        float32x4_t fb, ft;
                        if (use_line) {
                            const float32x4_t ub = vmulq_f32(dv, v_ibw);
                            const float32x4_t ut = vmulq_f32(dv, v_itw);
                            fb = exp_neg4(vmulq_n_f32(vmulq_f32(ub, ub), 0.5f));
                            ft = vmulq_f32(v_rat, exp_neg4(vmulq_n_f32(vmulq_f32(ut, ut), 0.5f)));
                        } else {
                            fb = ncdf4(vmulq_f32(dv, v_ibw));
                            ft = ncdf4(vmulq_f32(dv, v_itw));
                        }
                        const float* bp = brow + size_t(xso + rx) * 3u + size_t(c);
                        const float32x4_t val = {bp[0], bp[3], bp[6], bp[9]};
                        const float32x4_t inside = vminq_f32(vmaxq_f32(vmulq_f32(vsubq_f32(val, v_low), v_iamp), v_zero), v_cap);
                        const float32x4_t df = vsubq_f32(ft, fb);
                        const uint32x4_t pos = vcgeq_f32(df, v_zero);
                        const float32x4_t num = vbslq_f32(pos, vsubq_f32(v_cap, inside), inside);
                        const float32x4_t den = vmaxq_f32(v_eps, vbslq_f32(pos, vsubq_f32(v_cap, fb), fb));
                        const float32x4_t dz = vmulq_f32(vdivq_f32(vmulq_f32(num, df), den), v_amp);
                        const float32x4_t fl = vbslq_f32(active, vmulq_f32(pw_v, dz), v_zero);
                        vst1q_f32(pf.flux.data() + p, fl);
                    }
#endif
                    for (; rx < pw; ++rx) {
                        const size_t p = size_t(ry) * size_t(pw) + size_t(rx);
                        const float pw_f = field_patch[p] * prob_f;
                        pf.flux[psz + p] = pw_f;
                        if (pw_f <= 0.0f) continue;
                        const double d_val = double(do_patch[p]) - centre;
                        double fb = 0.0, ft = 0.0;
                        if (use_line) {
                            const double ub = d_val / bw;
                            const double ut = d_val / target_w;
                            fb = std::exp(-0.5 * ub * ub);
                            ft = ratio * std::exp(-0.5 * ut * ut);
                        } else {
                            fb = norm_cdf(d_val / bw);
                            ft = norm_cdf(d_val / target_w);
                        }
                        const double val = double(brow[(xso + rx) * 3 + c]);
                        const double inside = detail::clamp_v((val - low) * inv_amp, 0.0, cap);
                        const double df = ft - fb;
                        const double dz = ((df >= 0.0)
                            ? ((cap - inside) * df / std::max(1e-8, cap - fb))
                            : (inside * df / std::max(1e-8, fb))) * amp;
                        pf.flux[p] = float(double(pw_f) * dz);
                    }
                }
            }
            // A reflectance edge between two proportional RGB plateaus changes
            // brightness along one material direction. Different channel PSFs
            // already present in the base are not new coloured sharpening signal.
            if (mask_c && ridges_c == 0) {
                double chroma[2][3]{}, axis[3]{}, material[3]{}, var_chi=0;
                bool supported=true;
                for (int k=0;k<2;++k) {
                    for (int side=0;side<2;++side) {
                        double level[3]{}, mass[3]{};
                        for (int j=0;j<12;++j) {
                            const int b=side ? kStepBins-1-j : j;
                            for (int c=0;c<3;++c) {
                                level[c]+=f_vals[k][c][b];
                                mass[c]+=f_mass[k][c][b];
                            }
                        }
                        for (int c=0;c<3;++c) {
                            if (mass[c]<=0.0) supported=false;
                            level[c]/=std::max(1e-12,mass[c]);
                        }
                        const double total=level[0]+level[1]+level[2];
                        if (total<=1e-8) { supported=false; continue; }
                        for (int c=0;c<3;++c) {
                            const double s=side ? 1.0 : -1.0;
                            axis[c]+=s*level[c]*0.5;
                            material[c]+=level[c];
                            chroma[k][c]+=s*level[c]/total;
                            var_chi+=std::max(noise2[c],read_var+shot_gain*std::max(0.0,level[c]))/
                                     (std::max(1.0,mass[c])*total*total);
                        }
                    }
                }
                const double norm=axis[0]*axis[0]+axis[1]*axis[1]+axis[2]*axis[2];
                if (supported && norm>1e-12) {
                    double cross=0, err=0;
                    for (int c=0;c<3;++c) {
                        cross+=chroma[0][c]*chroma[1][c];
                        const double d=chroma[0][c]-chroma[1][c]; err+=d*d*.25;
                    }
                    const double signal=std::max(0.0,cross-err);
                    const double mm=material[0]*material[0]+material[1]*material[1]+material[2]*material[2];
                    const double am=axis[0]*material[0]+axis[1]*material[1]+axis[2]*material[2];
                    const double colour_fraction=detail::clamp_v(1.0-am*am/std::max(1e-24,mm*norm),0.0,1.0);
                    const double colour=colour_fraction*signal/(signal+err+.25*var_chi+1e-18);
                    auto& pf=prop_flows[pi];
                    if (mask_c!=7u) {
                        for (int c=0;c<3;++c) if (mask_c&(1u<<c))
                            for (size_t p=0;p<psz;++p) pf[c].flux[p]*=float(colour);
                    } else {
                        float* wt[3]={pf[0].flux.data()+psz,pf[1].flux.data()+psz,pf[2].flux.data()+psz};
                        for (size_t p=0;p<psz;++p) {
                            double dot=0;
                            for (int c=0;c<3;++c) if(wt[c][p]>0) dot+=axis[c]*pf[c].flux[p]/wt[c][p];
                            const float joint=std::min({wt[0][p],wt[1][p],wt[2][p]});
                            for (int c=0;c<3;++c) {
                                pf[c].flux[p]=float(colour*pf[c].flux[p]+(1.0-colour)*joint*axis[c]*(dot/norm));
                                wt[c][p]=float(colour*wt[c][p]+(1.0-colour)*joint);
                            }
                        }
                    }
                }
            }
            prop_mask[pi] = mask_c;
            prop_ridge_cnt[pi] = ridges_c;
        }
        }
        if(std::getenv("NS_TRACE"))std::fprintf(stderr,"[NsCert] rejected=%zu all=%zu\n",ns_cert_no,3*(p1-p0));
    };

    const int eff_it = std::min<int>(std::max(1, inner_threads), int(std::max<size_t>(1u, n_prop / 16u)));
    if (eff_it <= 1) {
        eval_prop_range(0, n_prop);
    } else {
        std::vector<hqp::Thread> pool;
        pool.reserve(size_t(eff_it - 1));
        for (int t = 1; t < eff_it; ++t) {
            pool.emplace_back(eval_prop_range, (n_prop * size_t(t)) / size_t(eff_it), (n_prop * size_t(t + 1)) / size_t(eff_it));
        }
        eval_prop_range(0, n_prop / size_t(eff_it));
        for (auto& th : pool) th.join();
    }

    // Deterministic sequential accumulation of weight & balanced zero-sum flows
    for (size_t pi = 0; pi < n_prop; ++pi) {
        const uint8_t mc = prop_mask[pi];
        if (!mc) continue;
        out_ridges += prop_ridge_cnt[pi];
        for (int c = 0; c < 3; ++c) {
            if ((mc & (1u << c)) == 0u) continue;
            ++out_fits;
            const auto& pf = prop_flows[pi][size_t(c)];
            const int ph = pf.ye - pf.ys, pw = pf.xe - pf.xs;
            const size_t psz = size_t(ph) * size_t(pw);
            const float* __restrict pw_arr = pf.flux.data() + psz;
            for (int ry = 0; ry < ph; ++ry) {
                float* __restrict wrow = weight.data() + size_t(pf.ys + ry) * size_t(Wo) * 3u;
                for (int rx = 0; rx < pw; ++rx) {
                    const float pw_f = pw_arr[size_t(ry) * size_t(pw) + size_t(rx)];
                    if (pw_f > 0.0f) wrow[(pf.xs + rx) * 3 + c] += pw_f;
                }
            }
        }
    }

    for (size_t i = 0; i < no3; ++i) {
        shape_conf_out[i] = std::min(1.0f, weight[i]);
        weight[i] = std::max(1.0f, weight[i]);
        sharp_out[i] = base[i];
    }

    for (size_t pi = 0; pi < n_prop; ++pi) {
        const uint8_t mc = prop_mask[pi];
        if (!mc) continue;
        for (int c = 0; c < 3; ++c) {
            if ((mc & (1u << c)) == 0u) continue;
            auto& pf = prop_flows[pi][size_t(c)];
            const int ph = pf.ye - pf.ys, pw = pf.xe - pf.xs;
            double up = 0.0, down = 0.0;
            for (int ry = 0; ry < ph; ++ry) {
                const float* __restrict wrow = weight.data() + size_t(pf.ys + ry) * size_t(Wo) * 3u;
                for (int rx = 0; rx < pw; ++rx) {
                    const size_t p = size_t(ry) * size_t(pw) + size_t(rx);
                    const float f = pf.flux[p] / wrow[(pf.xs + rx) * 3 + c];
                    pf.flux[p] = f;
                    if (f > 0.0f) up += double(f);
                    else if (f < 0.0f) down += double(-f);
                }
            }
            const double amount = std::min(up, down);
            const float s_pos = float(amount / std::max(1e-15, up));
            const float s_neg = float(amount / std::max(1e-15, down));
            for (int ry = 0; ry < ph; ++ry) {
                float* __restrict srow = sharp_out + size_t(pf.ys + ry) * size_t(Wo) * 3u;
                for (int rx = 0; rx < pw; ++rx) {
                    const float f = pf.flux[size_t(ry) * size_t(pw) + size_t(rx)];
                    srow[(pf.xs + rx) * 3 + c] += (f >= 0.0f) ? (f * s_pos) : (f * s_neg);
                }
            }
        }
    }
}

extern "C" void* rs_m5_open(int,int,int,int,const float*const[3],const float*const[3],const float*,const float*,const float*,const float*,const float**);
extern "C" bool rs_m5_dirs(void*,const float*,const float*,const float*,const float**);
extern "C" void rs_m5_close(void*);
extern "C" bool rs_m5_step2_fused(int,int,int,const float*const[3],const float*const[3],const float*,const float*,const float*,const float*,float,float,int,const float*,int,const float*,const float*,float*);
extern "C" bool nat_m5_blurs(const float*const*,float*const*,int,int,int,int,const float*);
inline bool nat_m5_gauss(const float*const* src,float*const* dst,int count,int h,int w,double sigma){
    int r=int(4.*sigma+.5);if(w<2*r+4||r>13)return false;
    float k[27];double sum=0.;for(int j=-r;j<=r;++j){double v=std::exp(-.5*(double(j)/sigma)*(double(j)/sigma));k[r+j]=float(v);sum+=v;}
    const float inv=float(1./sum);for(int j=0;j<2*r+1;++j)k[j]*=inv;
    return nat_m5_blurs(src,dst,count,h,w,r,k);
}
struct Step2Scratch {
    std::vector<float> dview0, dview1, dir0, dir1;
    std::vector<float> up_h_buf, res_q_buf;
    std::vector<float> prod, diff2, prod2, sign_s, noise_s, prod2_s;
    std::vector<float> node, inc, node_avg, ninc_avg;
};

// Step 2: joint_sharp 2-iteration reproducible CFA-residual AC backprojection
inline void run_step2_joint_residual(
    float* __restrict sharp, const float* __restrict shape_conf, int Ho, int Wo, int scale,
    const float* __restrict m0, const float* __restrict m1, const float* __restrict m3,
    const float* __restrict z0, const float* __restrict z1, const float* __restrict z3,
    const uint8_t* __restrict nz_q,
    int Hq, int Wq, double sigma,
    Step2Scratch& s2, LatticeScratch& lsc, std::vector<float>& scratch_a, std::vector<float>& scratch_b
) {
    const size_t no = size_t(Ho) * size_t(Wo);
    const size_t no3 = no * 3u;
    const double s_rep = 3.2 * double(scale);
    const double s_ac = 2.6 * double(scale);
    const double indep_side = 3.2 / std::max(0.75, 1.6 * sigma);
    const double inv_indep_area = 1.0 / (indep_side * indep_side);

    auto ensure_s2 = [&]() {
        if (s2.dview0.size() == no3) return;
        s2.dview0.resize(no3); s2.dview1.resize(no3);
        s2.dir0.resize(no3);   s2.dir1.resize(no3);
        s2.prod.resize(no3);   s2.diff2.resize(no3);   s2.prod2.resize(no3);
        s2.sign_s.resize(no3); s2.noise_s.resize(no3); s2.prod2_s.resize(no3);
        s2.node.resize(no3);   s2.inc.resize(no3);
        s2.node_avg.resize(no3); s2.ninc_avg.resize(no3);
    };

    if(scale==1&&!lsc.ff_compact&&size_t(Hq)*Wq>=32768u){
        const int r=int(std::ceil(3.5*sigma*double(kQ))),ks=2*r+1;
        std::vector<float> kg(ks),kt(ks),ku(ks);
        for(int k=-r;k<=r;++k){double pos=double(k)/kQ,gv=std::exp(-.5*(pos/sigma)*(pos/sigma));
            kg[k+r]=float(gv);kt[k+r]=float(gv*pos);ku[k+r]=float(gv*pos*pos);}
        const float* ms[]={m0,m1,m3},*zs[]={z0,z1,z3};
        const int r_rep=int(4.0*s_rep+0.5),r_ac=int(4.0*s_ac+0.5);
        if(r_rep>=1&&r_rep<=20&&r_ac>=1&&r_ac<=20&&Wo>=2*r_rep+4&&Ho>=2*r_rep+4){
            auto make_gker=[](int rad,double sig,float* out){
                double sum=0.;
                for(int j=-rad;j<=rad;++j){const double v=std::exp(-0.5*(double(j)/sig)*(double(j)/sig));out[rad+j]=float(v);sum+=v;}
                const float inv=float(1./sum);for(int j=0;j<2*rad+1;++j)out[j]*=inv;
            };
            float k_rep[41],k_ac[41];
            make_gker(r_rep,s_rep,k_rep);
            make_gker(r_ac,s_ac,k_ac);
            if(rs_m5_step2_fused(Hq,Wq,r,ms,zs,kg.data(),kt.data(),ku.data(),&dicts().lanczos_s1[0][0],
                                 float(0.035*sigma*sigma),float(inv_indep_area),
                                 r_rep,k_rep,r_ac,k_ac,shape_conf,sharp)){
                return;
            }
        }
        ensure_s2();
        const float* moments=nullptr;
        struct RsScope{void* p;~RsScope(){if(p)rs_m5_close(p);}};
        RsScope ctx{rs_m5_open(Hq,Wq,4,r,ms,zs,kg.data(),kt.data(),ku.data(),&dicts().lanczos_s1[0][0],&moments)};
        if(ctx.p){
            // Geometry is computed once; the scalar normal-equation evaluation
            // uses the H4 CPU's FP32 divisions and contraction order.
            std::vector<FFG> g(no3*3);
            const float reg=float(0.035*sigma*sigma);
            for(int f=0;f<3;++f){
                const float* base=moments+size_t(f)*no3*9;float* dst=f==0?s2.dview0.data():s2.dview1.data();
                auto* geom=g.data()+size_t(f)*no3;
                for(size_t i=0;i<no3;++i){const auto* u=base+9*i;
                    const float id=1.f/std::max(1e-8f,u[0]),av=u[1]*id;
                    if(u[0]>.025f){const float mx=u[2]*id,my=u[3]*id;
                        const float vx=u[6]*id-mx*mx+reg,vy=u[7]*id-my*my+reg,xy=u[8]*id-mx*my;
                        const float det=std::max(1e-10f,vx*vy-xy*xy);geom[i]={id,mx,my,vx,vy,xy,det};
                        if(f<2){const float cx=u[4]*id-av*mx,cy=u[5]*id-av*my;
                            dst[i]=av-(mx*(vy*cx-xy*cy)+my*(vx*cy-xy*cx))/det;}
                    }else{geom[i]={id,0,0,0,0,0,0};if(f<2)dst[i]=av;}
                }
            }
            bool success=true;
            std::vector<float> before(sharp,sharp+no3);
    for (int iter = 0; iter < 2; ++iter) {
        const float* vals=nullptr;
        if(!rs_m5_dirs(ctx.p,s2.dview0.data(),s2.dview1.data(),sharp,&vals)){success=false;break;}
        for(int f=0;f<3;++f){
            float* dst=f==0?s2.dir0.data():(f==1?s2.dir1.data():s2.inc.data());
            const auto* geo=g.data()+size_t(f)*no3;const float* u=vals+size_t(f)*no3*3;
            for(size_t i=0;i<no3;++i){
                const auto& t=geo[i];const auto* v=u+3*i;float av=v[0]*t.id;
                if(t.det>0.f){const float cx=v[1]*t.id-av*t.x,cy=v[2]*t.id-av*t.y;
                    dst[i]=av-(t.x*(t.vy*cx-t.xy*cy)+t.y*(t.vx*cy-t.xy*cx))/t.det;}else dst[i]=av;
            }
        }
        for (size_t i = 0; i < no3; ++i) {
            const float d1 = s2.dir0[i], d2 = s2.dir1[i];
            const float p = d1 * d2;
            const float df = d1 - d2;
            s2.prod[i] = p;
            s2.diff2[i] = df * df;
            s2.prod2[i] = p * p;
        }

        gaussian_filter_hwc3_reflect(s2.prod.data(), s2.sign_s.data(), Ho, Wo, s_rep, 4.0, scratch_a, scratch_b);
        gaussian_filter_hwc3_reflect(s2.diff2.data(), s2.noise_s.data(), Ho, Wo, s_rep, 4.0, scratch_a, scratch_b);
        gaussian_filter_hwc3_reflect(s2.prod2.data(), s2.prod2_s.data(), Ho, Wo, s_rep, 4.0, scratch_a, scratch_b);

        for (size_t i = 0; i < no3; ++i) {
            const double sg = double(s2.sign_s[i]);
            const double nz = 0.25 * double(s2.noise_s[i]);
            const double err = std::sqrt(std::max(1e-24, double(s2.prod2_s[i]) - sg * sg) * inv_indep_area);
            const double sig = std::max(0.0, sg - err);
            const float rep = float(sig / (sig + nz + 1e-12));
            s2.node[i] = std::sqrt(rep) * std::sqrt(std::max(0.0f, 1.0f - shape_conf[i]));
        }


        for (size_t i = 0; i < no3; ++i) s2.prod[i] = s2.node[i] * s2.inc[i];

        gaussian_filter_hwc3_reflect(s2.node.data(), s2.node_avg.data(), Ho, Wo, s_ac, 4.0, scratch_a, scratch_b);
        gaussian_filter_hwc3_reflect(s2.prod.data(), s2.ninc_avg.data(), Ho, Wo, s_ac, 4.0, scratch_a, scratch_b);

        for (size_t i = 0; i < no3; ++i) {
            sharp[i] += s2.node[i] * (s2.inc[i] * s2.node_avg[i] - s2.ninc_avg[i]);
        }

        if (iter == 0) {
            gaussian_filter_hwc3_reflect(s2.dir0.data(), s2.node_avg.data(), Ho, Wo, s_ac, 4.0, scratch_a, scratch_b);
            gaussian_filter_hwc3_reflect(s2.dir1.data(), s2.ninc_avg.data(), Ho, Wo, s_ac, 4.0, scratch_a, scratch_b);
            for (size_t i = 0; i < no3; ++i) {
                s2.dview0[i] += s2.dir0[i] - s2.node_avg[i];
                s2.dview1[i] += s2.dir1[i] - s2.ninc_avg[i];
            }
        }
    }
            if(success)return;
            std::copy(before.begin(),before.end(),sharp);
        }
    }

    ensure_s2();
    lattice_hwc3(m0, z0, Hq, Wq, sigma, scale, true, s2.dview0.data(), lsc);
    lattice_hwc3(m1, z1, Hq, Wq, sigma, scale, true, s2.dview1.data(), lsc);

    for (int iter = 0; iter < 2; ++iter) {
        scatter_hwc3(s2.dview0.data(), Ho, Wo, m0, z0, nz_q, 1u, Hq, Wq, sigma, scale, s2.dir0.data(), s2.up_h_buf, s2.res_q_buf, lsc);
        scatter_hwc3(s2.dview1.data(), Ho, Wo, m1, z1, nz_q, 2u, Hq, Wq, sigma, scale, s2.dir1.data(), s2.up_h_buf, s2.res_q_buf, lsc);

        for (size_t i = 0; i < no3; ++i) {
            const float d1 = s2.dir0[i], d2 = s2.dir1[i];
            const float p = d1 * d2;
            const float df = d1 - d2;
            s2.prod[i] = p;
            s2.diff2[i] = df * df;
            s2.prod2[i] = p * p;
        }

        const float* rs0[]={s2.prod.data(),s2.diff2.data(),s2.prod2.data()};
        float* rd0[]={s2.sign_s.data(),s2.noise_s.data(),s2.prod2_s.data()};
        if(!(lsc.ff_compact&&scale==1&&nat_m5_gauss(rs0,rd0,3,Ho,Wo,s_rep))){
        gaussian_filter_hwc3_reflect(s2.prod.data(), s2.sign_s.data(), Ho, Wo, s_rep, 4.0, scratch_a, scratch_b);
        gaussian_filter_hwc3_reflect(s2.diff2.data(), s2.noise_s.data(), Ho, Wo, s_rep, 4.0, scratch_a, scratch_b);
        gaussian_filter_hwc3_reflect(s2.prod2.data(), s2.prod2_s.data(), Ho, Wo, s_rep, 4.0, scratch_a, scratch_b);

        }
        for (size_t i = 0; i < no3; ++i) {
            const double sg = double(s2.sign_s[i]);
            const double nz = 0.25 * double(s2.noise_s[i]);
            const double err = std::sqrt(std::max(1e-24, double(s2.prod2_s[i]) - sg * sg) * inv_indep_area);
            const double sig = std::max(0.0, sg - err);
            const float rep = float(sig / (sig + nz + 1e-12));
            s2.node[i] = std::sqrt(rep) * std::sqrt(std::max(0.0f, 1.0f - shape_conf[i]));
        }

        scatter_hwc3(sharp, Ho, Wo, m3, z3, nz_q, 7u, Hq, Wq, sigma, scale, s2.inc.data(), s2.up_h_buf, s2.res_q_buf, lsc);
        for (size_t i = 0; i < no3; ++i) s2.prod[i] = s2.node[i] * s2.inc[i];

        const float* rs1[]={s2.node.data(),s2.prod.data(),s2.dir0.data(),s2.dir1.data()};
        float* rd1[]={s2.node_avg.data(),s2.ninc_avg.data(),s2.sign_s.data(),s2.noise_s.data()};
        const bool nat_gauss=lsc.ff_compact&&scale==1&&nat_m5_gauss(rs1,rd1,iter==0?4:2,Ho,Wo,s_ac);
        if(!nat_gauss){
        gaussian_filter_hwc3_reflect(s2.node.data(), s2.node_avg.data(), Ho, Wo, s_ac, 4.0, scratch_a, scratch_b);
        gaussian_filter_hwc3_reflect(s2.prod.data(), s2.ninc_avg.data(), Ho, Wo, s_ac, 4.0, scratch_a, scratch_b);

        }
        for (size_t i = 0; i < no3; ++i) {
            sharp[i] += s2.node[i] * (s2.inc[i] * s2.node_avg[i] - s2.ninc_avg[i]);
        }

        if (iter == 0) {
            if(!nat_gauss){
            gaussian_filter_hwc3_reflect(s2.dir0.data(), s2.node_avg.data(), Ho, Wo, s_ac, 4.0, scratch_a, scratch_b);
            gaussian_filter_hwc3_reflect(s2.dir1.data(), s2.ninc_avg.data(), Ho, Wo, s_ac, 4.0, scratch_a, scratch_b);
            }
            for (size_t i = 0; i < no3; ++i) {
                s2.dview0[i] += s2.dir0[i] - (nat_gauss?s2.sign_s[i]:s2.node_avg[i]);
                s2.dview1[i] += s2.dir1[i] - (nat_gauss?s2.noise_s[i]:s2.ninc_avg[i]);
            }
        }
    }
}

struct PathFit {
    bool valid = false;
    double lo[3]{};
    double amp[3]{};
    double norm = 0.0;
    int index = 0;
    double centre = 0.0;
    double sigma = 0.0;
    double explained = 0.0;
    double shape = 0.0;
};


struct M5ColBatch {
    static constexpr int A=(kColAtoms+7)&~7,K=kColBinsPad;
    struct Part{double sumW=0.,absZ=0.,absR=0.;};
    struct Bound{double centre[3]{};Part fold[2][3]{};bool safe=true;};
    std::vector<M5ColHist> hist;std::vector<Bound> bound;
    std::vector<float> rhs,mom;bool ready=false;
    void prepare(M5ColHist* records,int count){
        (void)records;(void)count;
        ready=false;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(HQ_FROZEN_M1_ARITHMETIC)
        using Gemm=F2Batch::Gemm;
        static const Gemm gemm=[]()->Gemm{
#if defined(__APPLE__)
            void* p=dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate",RTLD_LOCAL|RTLD_LAZY);
            return p?reinterpret_cast<Gemm>(dlsym(p,"cblas_sgemm$NEWLAPACK")):nullptr;
#else
            return nullptr;
#endif
        }();
        if(!gemm)return;
        struct Bank {
            alignas(64) float dict[2*A][K]{};
            Bank(){const auto& d=dicts();for(int i=0;i<kColAtoms;++i)for(int j=0;j<kColBins;++j){
                dict[i][j]=float(d.shapes[i][j]);dict[A+i][j]=float(d.shapes2[i][j]);}}
        };static const Bank table;
        int nr=count*12;rhs.assign(size_t(nr)*K,0.f);mom.resize(size_t(nr)*2*A);
        bound.assign(size_t(count),{});
        for(int i=0;i<count;++i){auto& h=records[i];auto& v=bound[i];
            for(int c=0;c<3;++c){
                double sw=0.,sz=0.;for(int b=0;b<kColBins;++b){sw+=h.w[0][b][c]+h.w[1][b][c];sz+=h.z[0][b][c]+h.z[1][b][c];}
                const double center=sw>0.?sz/sw:0.;v.centre[c]=center;
                for(int f=0;f<2;++f){
                    auto& m=v.fold[f][c];float* w=rhs.data()+size_t(i*12+f*6+c*2)*K;float* z=w+K;
                    for(int b=0;b<kColBins;++b){
                        double ww=h.w[f][b][c],zz=h.z[f][b][c],r=std::fma(-center,ww,zz);
                        m.sumW+=ww;m.absZ+=std::abs(zz);m.absR+=std::abs(r);
                        if(!(ww>=0.&&ww<0x1p40&&std::abs(zz)<0x1p40&&std::abs(r)<0x1p40))v.safe=false;
                        w[b]=float(ww);z[b]=float(r);
                    }
                }
            }
        }
        gemm(101,111,112,nr,2*A,K,1.f,rhs.data(),K,table.dict[0],K,0.f,mom.data(),2*A);
        ready=true;
#endif
    }
};

inline PathFit fit_colour_path_1d(
    const double z[kColBins][3], const double w[kColBins][3], const double nvar[3],const M5ColBatch* batch=nullptr,int id=-1,int fold=-1
) noexcept {
    (void)batch;(void)id;(void)fold;
    PathFit res;
    double mass[3]{}, left16[3]{}, right16[3]{};
    double ws[3][kColBinsPad]{};
    double zs[3][kColBinsPad]{};
    for (int b = 0; b < kColBins; ++b) {
        for (int c = 0; c < 3; ++c) {
            mass[c] += w[b][c];
            ws[c][b] = w[b][c];
            zs[c][b] = z[b][c];
        }
    }
    for (int b = 0; b < 16; ++b) {
        for (int c = 0; c < 3; ++c) {
            left16[c] += w[b][c];
            right16[c] += w[kColBins - 16 + b][c];
        }
    }
    if (std::min({mass[0], mass[1], mass[2]}) < 8.0 ||
        std::min({left16[0], left16[1], left16[2]}) < 2.0 ||
        std::min({right16[0], right16[1], right16[2]}) < 2.0) {
        return res;
    }

    const auto& D = dicts();
    double means[3]{}, weights[3]{}, inv_mass[3]{}, inv_nvar[3]{};
    for (int c = 0; c < 3; ++c) {
        inv_mass[c] = 1.0 / mass[c];
        inv_nvar[c] = 1.0 / std::max(1e-9, nvar[c]);
        double zsum = 0.0;
        for (int b = 0; b < kColBins; ++b) zsum += zs[c][b];
        means[c] = zsum * inv_mass[c];
        weights[c] = mass[c] * inv_nvar[c];
    }

    int best_idx = 0;
    double best_score = -1.0;
    double best_cov[3]{}, best_vf[3]{1.0, 1.0, 1.0}, best_ef[3]{};

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(HQ_FROZEN_M1_ARITHMETIC)
    if(batch&&batch->ready&&id>=0&&fold>=0&&batch->bound[id].safe) {
        constexpr int A=M5ColBatch::A;
        const auto& bd=batch->bound[id];const float* row=batch->mom.data()+size_t(id)*12*2*A;
        alignas(64) double approx[A]{},upper[A]{};
        for(int c=0;c<3;++c){
            const int f=fold==1?1:0;const float* w=row+(f*6+c*2)*2*A,*z=w+2*A;
            const float* w2=fold==2?w+6*2*A:nullptr,*z2=fold==2?z+6*2*A:nullptr;
            auto a=bd.fold[f][c];if(fold==2){const auto& b=bd.fold[1][c];a.sumW+=b.sumW;a.absR+=b.absR;a.absZ+=b.absZ;}
            const double im=inv_mass[c],mu=means[c],cent=bd.centre[c],offset=cent-mu;
            // 65 products; gamma_(2*65+4) < 2^-16 for binary32. Include
            // rounding of both conversions, CPU FMA sums, centering, the
            // per-bin additions of the two folds, and FTZ of tiny inputs.
            const double ew=0x1p-15*(a.sumW*im)+0x1p-80;
            const double ec=0x1p-15*(a.absR*im)+std::abs(offset)*ew+
                0x1p-38*((a.absZ+std::abs(cent)*a.sumW)*im+std::abs(mu))+0x1p-80;
            // The analytic variance may be negative after subtraction; the
            // H4 floor is a lower bound in that case too.
            for(int ix=0;ix<kColAtoms;++ix){
                const double ef=(double(w[ix])+(w2?double(w2[ix]):0.))*im;
                const double eq=(double(w[A+ix])+(w2?double(w2[A+ix]):0.))*im;
                const double cv=(double(z[ix])+(z2?double(z2[ix]):0.))*im+offset*ef;
                const double var=eq-ef*ef;
                const double lo=std::max(1.e-10,var-ew*(1.+2.*std::abs(ef)+ew)-0x1p-45);
                const double hi=std::abs(cv)+ec;
                upper[ix]+=(hi*hi/lo)*weights[c];
                approx[ix]+=(cv*cv/std::max(1.e-10,var))*weights[c];
            }
        }
        int guess=int(std::max_element(approx,approx+kColAtoms)-approx);
        auto exact=[&](int ix){const auto* sh=D.shapes[ix],*sq=D.shapes2[ix];
            double sw[3]{},qw[3]{},sz[3]{};
            for(int b=0;b<kColBinsPad;++b)for(int c=0;c<3;++c){
                sw[c]=std::fma(sh[b],ws[c][b],sw[c]);qw[c]=std::fma(sq[b],ws[c][b],qw[c]);sz[c]=std::fma(sh[b],zs[c][b],sz[c]);}
            const double sw0=sw[0],sw1=sw[1],sw2=sw[2],qw0=qw[0],qw1=qw[1],qw2=qw[2],sz0=sz[0],sz1=sz[1],sz2=sz[2];
        const double ef[3] = {sw0 * inv_mass[0], sw1 * inv_mass[1], sw2 * inv_mass[2]};
        const double vf[3] = {
            std::max(1e-10, qw0 * inv_mass[0] - ef[0] * ef[0]),
            std::max(1e-10, qw1 * inv_mass[1] - ef[1] * ef[1]),
            std::max(1e-10, qw2 * inv_mass[2] - ef[2] * ef[2])
        };
        const double cov[3] = {
            sz0 * inv_mass[0] - ef[0] * means[0],
            sz1 * inv_mass[1] - ef[1] * means[1],
            sz2 * inv_mass[2] - ef[2] * means[2]
        };
        const double score = (cov[0] * cov[0] / vf[0]) * weights[0] +
                             (cov[1] * cov[1] / vf[1]) * weights[1] +
                             (cov[2] * cov[2] / vf[2]) * weights[2];
        if (score > best_score || (score==best_score && ix<best_idx)) {
            best_score = score;
            best_idx = ix;
            for (int c = 0; c < 3; ++c) {
                best_cov[c] = cov[c];
                best_vf[c] = vf[c];
                best_ef[c] = ef[c];
            }
        }
        };
        exact(guess);
        for(int j=0;j<kColAtoms;++j)if(j!=guess&&!(upper[j]*(1.+0x1p-38)<best_score))exact(j);
    }

    else {
    constexpr int group=4,ng=(kColAtoms+group-1)/group;
    struct PackedColour {
        alignas(64) double shapes[ng][kColBinsPad][group]{};
        alignas(64) double shapes2[ng][kColBinsPad][group]{};
        explicit PackedColour(const Dictionaries& d) {
            for(int a=0;a<kColAtoms;++a)for(int b=0;b<kColBinsPad;++b){
                shapes[a/group][b][a%group]=d.shapes[a][b];shapes2[a/group][b][a%group]=d.shapes2[a][b];
            }
        }
    };
    static const PackedColour packed(D);
    for(int block=0;block<ng;++block) {
        float64x2_t sw[3][2]{},qw[3][2]{},sz[3][2]{};
        for(int b=0;b<kColBinsPad;++b)for(int j=0;j<2;++j){
            const auto s=vld1q_f64(packed.shapes[block][b]+2*j),q=vld1q_f64(packed.shapes2[block][b]+2*j);
            for(int c=0;c<3;++c){
                sw[c][j]=vfmaq_n_f64(sw[c][j],s,ws[c][b]);qw[c][j]=vfmaq_n_f64(qw[c][j],q,ws[c][b]);
                sz[c][j]=vfmaq_n_f64(sz[c][j],s,zs[c][b]);
            }
        }
        double u[3][4],v[3][4],z[3][4];
        for(int c=0;c<3;++c)for(int j=0;j<2;++j){
            vst1q_f64(u[c]+2*j,sw[c][j]);vst1q_f64(v[c]+2*j,qw[c][j]);vst1q_f64(z[c]+2*j,sz[c][j]);}
        for(int j=0;j<4 && 4*block+j<kColAtoms;++j){
            const int ix=4*block+j;
            const double sw0=u[0][j],sw1=u[1][j],sw2=u[2][j],qw0=v[0][j],qw1=v[1][j],qw2=v[2][j],
                         sz0=z[0][j],sz1=z[1][j],sz2=z[2][j];
        const double ef[3] = {sw0 * inv_mass[0], sw1 * inv_mass[1], sw2 * inv_mass[2]};
        const double vf[3] = {
            std::max(1e-10, qw0 * inv_mass[0] - ef[0] * ef[0]),
            std::max(1e-10, qw1 * inv_mass[1] - ef[1] * ef[1]),
            std::max(1e-10, qw2 * inv_mass[2] - ef[2] * ef[2])
        };
        const double cov[3] = {
            sz0 * inv_mass[0] - ef[0] * means[0],
            sz1 * inv_mass[1] - ef[1] * means[1],
            sz2 * inv_mass[2] - ef[2] * means[2]
        };
        const double score = (cov[0] * cov[0] / vf[0]) * weights[0] +
                             (cov[1] * cov[1] / vf[1]) * weights[1] +
                             (cov[2] * cov[2] / vf[2]) * weights[2];
        if (score > best_score) {
            best_score = score;
            best_idx = ix;
            for (int c = 0; c < 3; ++c) {
                best_cov[c] = cov[c];
                best_vf[c] = vf[c];
                best_ef[c] = ef[c];
            }
        }
        }
    }
    }
#else
    const double* __restrict w0 = ws[0], * __restrict w1 = ws[1], * __restrict w2 = ws[2];
    const double* __restrict z0 = zs[0], * __restrict z1 = zs[1], * __restrict z2 = zs[2];
    for (int ix = 0; ix < kColAtoms; ++ix) {
        const double* __restrict sh = D.shapes[ix];
        const double* __restrict sq = D.shapes2[ix];
        double sw0 = 0.0, sw1 = 0.0, sw2 = 0.0;
        double qw0 = 0.0, qw1 = 0.0, qw2 = 0.0;
        double sz0 = 0.0, sz1 = 0.0, sz2 = 0.0;
        for (int b = 0; b < kColBinsPad; ++b) {
            const double s = sh[b], q = sq[b];
            sw0 += s * w0[b]; sw1 += s * w1[b]; sw2 += s * w2[b];
            qw0 += q * w0[b]; qw1 += q * w1[b]; qw2 += q * w2[b];
            sz0 += s * z0[b]; sz1 += s * z1[b]; sz2 += s * z2[b];
        }
        const double ef[3] = {sw0 * inv_mass[0], sw1 * inv_mass[1], sw2 * inv_mass[2]};
        const double vf[3] = {
            std::max(1e-10, qw0 * inv_mass[0] - ef[0] * ef[0]),
            std::max(1e-10, qw1 * inv_mass[1] - ef[1] * ef[1]),
            std::max(1e-10, qw2 * inv_mass[2] - ef[2] * ef[2])
        };
        const double cov[3] = {
            sz0 * inv_mass[0] - ef[0] * means[0],
            sz1 * inv_mass[1] - ef[1] * means[1],
            sz2 * inv_mass[2] - ef[2] * means[2]
        };
        const double score = (cov[0] * cov[0] / vf[0]) * weights[0] +
                             (cov[1] * cov[1] / vf[1]) * weights[1] +
                             (cov[2] * cov[2] / vf[2]) * weights[2];
        if (score > best_score) {
            best_score = score;
            best_idx = ix;
            for (int c = 0; c < 3; ++c) {
                best_cov[c] = cov[c];
                best_vf[c] = vf[c];
                best_ef[c] = ef[c];
            }
        }
    }

#endif

    double amp[3]{}, lo[3]{};
    for (int c = 0; c < 3; ++c) {
        amp[c] = best_cov[c] / best_vf[c];
        lo[c] = means[c] - amp[c] * best_ef[c];
    }
    const double size = std::sqrt(amp[0] * amp[0] + amp[1] * amp[1] + amp[2] * amp[2]);
    if (size < 1e-5) return res;

    double m_bin[kColBins][3]{};
    double energy[3]{}, err[3]{};
    const double* __restrict sh_best = D.shapes[best_idx];
    for (int b = 0; b < kColBins; ++b) {
        for (int c = 0; c < 3; ++c) {
            const double mv = z[b][c] / std::max(1e-10, w[b][c]);
            m_bin[b][c] = mv;
            const double dm = mv - means[c];
            const double rs = mv - lo[c] - sh_best[b] * amp[c];
            energy[c] += w[b][c] * dm * dm;
            err[c] += w[b][c] * rs * rs;
        }
    }
    const double sum_err_w = err[0] * inv_nvar[0] + err[1] * inv_nvar[1] + err[2] * inv_nvar[2];
    const double sum_eng_w = energy[0] * inv_nvar[0] + energy[1] * inv_nvar[1] + energy[2] * inv_nvar[2];
    const double explained = detail::clamp_v(1.0 - sum_err_w / std::max(1e-8, sum_eng_w), 0.0, 1.0);

    double ex[3]{}, vx[3]{}, slope[3]{};
    for (int b = 0; b < kColBins; ++b) {
        const double g = D.grid65[b];
        for (int c = 0; c < 3; ++c) ex[c] += w[b][c] * g;
    }
    for (int c = 0; c < 3; ++c) ex[c] *= inv_mass[c];
    for (int b = 0; b < kColBins; ++b) {
        const double g = D.grid65[b];
        for (int c = 0; c < 3; ++c) {
            const double dx = g - ex[c];
            vx[c] += w[b][c] * dx * dx;
            slope[c] += z[b][c] * dx;
        }
    }
    for (int c = 0; c < 3; ++c) slope[c] /= std::max(1e-8, vx[c]);

    double sse = 0.0;
    for (int b = 0; b < kColBins; ++b) {
        const double g = D.grid65[b];
        for (int c = 0; c < 3; ++c) {
            const double lin = m_bin[b][c] - (means[c] + slope[c] * (g - ex[c]));
            sse += (w[b][c] * lin * lin) * inv_nvar[c];
        }
    }
    const double shape = detail::clamp_v(1.0 - sum_err_w / std::max(1e-10, sse), 0.0, 1.0);

    res.valid = true;
    for (int c = 0; c < 3; ++c) {
        res.lo[c] = lo[c];
        res.amp[c] = amp[c];
    }
    res.norm = size;
    res.index = best_idx;
    res.centre = D.mu187[best_idx];
    res.sigma = D.sigma187[best_idx];
    res.explained = explained;
    res.shape = shape;
    return res;
}

// The finite edge grid and scalar sigma specify the entire coefficient and
// reflection layout. Reuse the tap sequence across all colour components and
// proposals. A SIMD lane owns one output (never a reduction tree across taps).
struct M5Gauss65 {
    int r;double k[63]{};
    M5Gauss65(double sigma) noexcept:r(std::min(int(4.*sigma+.5),31)){
        double sum=0.;for(int i=-r;i<=r;++i){double v=std::exp(-.5*(double(i)/sigma)*(double(i)/sigma));k[i+r]=v;sum+=v;}
        const double inv=1./sum;for(int i=0;i<=2*r;++i)k[i]*=inv;
    }
    void run(const double* src,double* dst,bool reflect)const noexcept {
        alignas(16) double pad[kColBins+62];
        std::memcpy(pad+r,src,kColBins*sizeof(double));
        for(int i=0;i<r;++i){
            pad[i]=src[reflect?idx_reflect_scipy(i-r,kColBins):0];
            pad[r+kColBins+i]=src[reflect?idx_reflect_scipy(kColBins+i,kColBins):kColBins-1];
        }
        int i=0;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(HQ_FROZEN_M1_ARITHMETIC)
        for(;i+8<=kColBins;i+=8){float64x2_t s[4]{};
            for(int j=0;j<=2*r;++j)for(int g=0;g<4;++g)s[g]=vfmaq_n_f64(s[g],vld1q_f64(pad+i+j+2*g),k[j]);
            for(int g=0;g<4;++g)vst1q_f64(dst+i+2*g,s[g]);}
#endif
        for(;i<kColBins;++i){double z=0.;for(int j=0;j<=2*r;++j)z+=k[j]*pad[i+j];dst[i]=z;}
    }
};

inline void gauss1d_65(const double* src, double* dst, double sigma, bool reflect_mode) noexcept {
    static const M5Gauss65 a(2.1),b(1.6),c(2.4);
    if(sigma==2.1){a.run(src,dst,reflect_mode);return;}
    if(sigma==1.6){b.run(src,dst,reflect_mode);return;}
    if(sigma==2.4){c.run(src,dst,reflect_mode);return;}
    const int rad = int(4.0 * sigma + 0.5);
    double kw[64];
    const int eff_r = std::min(rad, 31);
    double ksum = 0.0;
    for (int k = -eff_r; k <= eff_r; ++k) {
        const double w = std::exp(-0.5 * (double(k) / sigma) * (double(k) / sigma));
        kw[k + eff_r] = w;
        ksum += w;
    }
    const double inv = 1.0 / ksum;
    for (int k = 0; k <= 2 * eff_r; ++k) kw[k] *= inv;

    for (int i = 0; i < kColBins; ++i) {
        double acc = 0.0;
        for (int k = -eff_r; k <= eff_r; ++k) {
            const int j = reflect_mode ? idx_reflect_scipy(i + k, kColBins)
                                       : detail::clamp_v(i + k, 0, kColBins - 1);
            acc += kw[k + eff_r] * src[j];
        }
        dst[i] = acc;
    }
}

inline void smoothed_orth_residual_65(
    const double z[kColBins][3], const double w[kColBins][3],
    const double model[kColBins][3], double bw, const double axis[3],
    double out[kColBins][3]
) noexcept {
    double raw_res[3][kColBins]{};
    double w_col[3][kColBins]{};
    double sm_val[3][kColBins]{};
    double sm_mass[3][kColBins]{};
    for (int b = 0; b < kColBins; ++b) {
        for (int c = 0; c < 3; ++c) {
            raw_res[c][b] = z[b][c] - w[b][c] * model[b][c];
            w_col[c][b] = w[b][c];
        }
    }
    for (int c = 0; c < 3; ++c) {
        gauss1d_65(raw_res[c], sm_val[c], bw, false);  // mode="nearest"
        gauss1d_65(w_col[c], sm_mass[c], bw, false);   // mode="nearest"
    }
    for (int b = 0; b < kColBins; ++b) {
        const double r0 = sm_val[0][b] / std::max(1e-8, sm_mass[0][b]);
        const double r1 = sm_val[1][b] / std::max(1e-8, sm_mass[1][b]);
        const double r2 = sm_val[2][b] / std::max(1e-8, sm_mass[2][b]);
        const double proj = r0 * axis[0] + r1 * axis[1] + r2 * axis[2];
        out[b][0] = r0 - proj * axis[0];
        out[b][1] = r1 - proj * axis[1];
        out[b][2] = r2 - proj * axis[2];
    }
}

// Step 3: colour_path.correct(data, sharp, scale, mode="measured")
inline void run_step3_colour_path(
    float* __restrict sharp_io, int Ho, int Wo, int scale,
    const float* __restrict m0, const float* __restrict m1,
    const float* __restrict z0, const float* __restrict z1,
    const uint64_t* __restrict nz_bits_don, int qwords,
    int Hq, int Wq, const double noise_in[3], const std::vector<Proposal>& choices,
    std::vector<float>& scratch_a, std::vector<float>& scratch_b,
    size_t& out_accepted, int inner_threads = 1,
    double read_var = 0.0, double shot_gain = 0.0,bool ff_native_input=false,std::vector<M5ColHist>* joint_hist=nullptr
) {
    const auto& D = dicts();
    const size_t no = size_t(Ho) * size_t(Wo);
    const size_t no3 = no * 3u;
    std::vector<float> out_acc(no3, 0.0f);
    std::vector<float> weight(no, 0.0f);

    const double noise[3] = {
        std::max(1e-8, noise_in[0]),
        std::max(1e-8, noise_in[1]),
        std::max(1e-8, noise_in[2])
    };
    const int r_q = 12 * kQ;
    const int r_o = 12 * scale;

    struct ColPatch {
        bool valid = false;
        int yso = 0, yeo = 0, xso = 0, xeo = 0;
        std::vector<float> wq;
        std::vector<float> adj3;
    };

    const size_t n_ch = choices.size();
    std::vector<ColPatch> col_patches(n_ch);

    auto eval_col_range = [&](size_t c0, size_t c1) {
        std::vector<float> do_patch, to_patch;
        M5ColBatch batch;
        for(size_t start=c0;start<c1;start+=16){
        const int count=int(std::min<size_t>(16,c1-start));
        if(!joint_hist)batch.hist.assign(size_t(count),{});
        auto* hc=joint_hist?joint_hist->data()+start:batch.hist.data();
        for(int i=0;i<count;++i){const size_t ci=start+i;auto& hist=hc[i];
            const auto& pr = choices[ci];
            const int iy_q = pr.y * kQ;
            const int ix_q = pr.x * kQ;
            const int ysq = std::max(0, iy_q - r_q), yeq = std::min(Hq, iy_q + r_q + 1);
            const int xsq = std::max(0, ix_q - r_q), xeq = std::min(Wq, ix_q + r_q + 1);
            const int w_beg = xsq >> 6;
            const int w_end = (xeq - 1) >> 6;
            const uint64_t lo_mask = ~uint64_t(0) << (xsq & 63);
            const uint64_t hi_mask = (xeq & 63) ? ((uint64_t(1) << (xeq & 63)) - 1u) : ~uint64_t(0);

            auto &zo0=hist.z[0],&wo0=hist.w[0],&zo1=hist.z[1],&wo1=hist.w[1];
            const float inv_q = 1.0f / float(kQ);

            if(!joint_hist) for (int py = ysq; py < yeq; ++py) {
                const float dy = float(py - iy_q) * inv_q;
                const uint64_t* __restrict rbits = nz_bits_don + size_t(py) * size_t(qwords);
                const size_t row_q3 = size_t(py) * size_t(Wq) * 3u;
                for (int wi = w_beg; wi <= w_end; ++wi) {
                    uint64_t word = rbits[wi];
                    if (wi == w_beg) word &= lo_mask;
                    if (wi == w_end) word &= hi_mask;
                    while (word != 0u) {
                        const int bit = __builtin_ctzll(word);
                        word &= (word - 1u);
                        const int px = (wi << 6) + bit;
                        const float dx = float(px - ix_q) * inv_q;
                        const float t = -dx * pr.ny + dy * pr.nx;
                        if (std::fabs(t) >= 11.5f) continue;
                        const float d = dx * pr.nx + dy * pr.ny;
                        const int j = int(std::rint((d + 8.0f) * 4.0f));
                        if (unsigned(j) >= unsigned(kColBins)) continue;
                        const double wt = cos2_half_pi_d(double(t) * (kPi / 23.0));
                        const size_t idx=ff_native_input?(size_t(py/4)*(Wq/4)+px/4)*3:row_q3+size_t(px)*3u;
                        for (int c = 0; c < 3; ++c) {
                            const float mk0 = m0[idx + c], mk1 = m1[idx + c];
                            if (mk0 > 0.0f) { wo0[j][c] += wt * double(mk0); zo0[j][c] += wt * double(z0[idx + c]); }
                            if (mk1 > 0.0f) { wo1[j][c] += wt * double(mk1); zo1[j][c] += wt * double(z1[idx + c]); }
                        }
                    }
                }
            }

            auto& loc_noise=hist.noise;
            for (int c = 0; c < 3; ++c) {
                double m_sum_c = 0.0, z_sum_c = 0.0;
                for (int b = 0; b < kColBins; ++b) {
                    m_sum_c += wo0[b][c] + wo1[b][c];
                    z_sum_c += zo0[b][c] + zo1[b][c];
                }
                const double loc_mean_c = std::max(0.0, z_sum_c / std::max(1e-10, m_sum_c));
                loc_noise[c] = std::max(noise[c], read_var + shot_gain * loc_mean_c);
            }
        }
        batch.prepare(hc,count);
        for(int i=0;i<count;++i){const size_t ci=start+i;auto& hist=hc[i];
            const auto& pr=choices[ci];auto &zo0=hist.z[0],&wo0=hist.w[0],&zo1=hist.z[1],&wo1=hist.w[1];
            const auto& loc_noise=hist.noise;
            const double loc_mean_noise = (loc_noise[0] + loc_noise[1] + loc_noise[2]) / 3.0;

            const PathFit fa = fit_colour_path_1d(zo0, wo0, loc_noise,&batch,i,0);
            if (!fa.valid || fa.explained < 0.52) continue;
            if(fa.explained*std::sqrt(fa.shape)*double(pr.coh)<.04)continue;
            const PathFit fb = fit_colour_path_1d(zo1, wo1, loc_noise,&batch,i,1);
            if (!fb.valid) continue;

            const double dot = (fa.amp[0] * fb.amp[0] + fa.amp[1] * fb.amp[1] + fa.amp[2] * fb.amp[2]) /
                               (fa.norm * fb.norm);
            if (dot <= 0.55 || std::min(fa.explained, fb.explained) < 0.52) continue;

            const double dc = (fa.centre - fb.centre) / 0.80;
            double q = detail::clamp_v((dot - 0.55) / 0.45, 0.0, 1.0) *
                       std::min(fa.explained, fb.explained) *
                       std::sqrt(std::min(fa.shape, fb.shape)) *
                       double(pr.coh) *
                       std::exp(-0.5 * dc * dc);
            double info = 0.0;
            for (int c = 0; c < 3; ++c) {
                const double inv_n = 1.0 / std::max(loc_noise[c], 1e-9);
                info += (fa.amp[c] * fa.amp[c] + fb.amp[c] * fb.amp[c]) * inv_n;
            }
            q *= info / (info + 24.0);
            if (q < 0.04) continue;
            double z_tot[kColBins][3]{}, w_tot[kColBins][3]{};
            for (int b = 0; b < kColBins; ++b) {
                for (int c = 0; c < 3; ++c) {
                    z_tot[b][c] = zo0[b][c] + zo1[b][c];
                    w_tot[b][c] = wo0[b][c] + wo1[b][c];
                }
            }
            const PathFit fit = fit_colour_path_1d(z_tot, w_tot, loc_noise,&batch,i,2);
            if (!fit.valid) continue;

            const double axis[3] = {fit.amp[0] / fit.norm, fit.amp[1] / fit.norm, fit.amp[2] / fit.norm};


            const int iy_o = pr.y * scale;
            const int ix_o = pr.x * scale;
            const int yso = std::max(0, iy_o - r_o), yeo = std::min(Ho, iy_o + r_o + 1);
            const int xso = std::max(0, ix_o - r_o), xeo = std::min(Wo, ix_o + r_o + 1);
            const int ph = yeo - yso, pw = xeo - xso;
            const size_t psz = size_t(ph) * size_t(pw);
            do_patch.resize(psz);
            to_patch.resize(psz);

            double vb[kColBins][3]{}, wb[kColBins][3]{};
            const float inv_s = 1.0f / float(scale);
            for (int ry = 0; ry < ph; ++ry) {
                const float dy = float((yso + ry) - iy_o) * inv_s;
                const float* __restrict srow = sharp_io + size_t(yso + ry) * size_t(Wo) * 3u;
                for (int rx = 0; rx < pw; ++rx) {
                    const float dx = float((xso + rx) - ix_o) * inv_s;
                    const float d = dx * pr.nx + dy * pr.ny;
                    const float t = -dx * pr.ny + dy * pr.nx;
                    const size_t p = size_t(ry) * size_t(pw) + size_t(rx);
                    do_patch[p] = d;
                    to_patch[p] = t;
                    if (std::fabs(t) < 11.5f) {
                        const int j = int(std::rint((d + 8.0f) * 4.0f));
                        if (unsigned(j) < unsigned(kColBins)) {
                            const double wt = cos2_half_pi_d(double(t) * (kPi / 23.0));
                            const float* sp = srow + size_t(xso + rx) * 3u;
                            wb[j][0] += wt; wb[j][1] += wt; wb[j][2] += wt;
                            vb[j][0] += wt * double(sp[0]);
                            vb[j][1] += wt * double(sp[1]);
                            vb[j][2] += wt * double(sp[2]);
                        }
                    }
                }
            }

            double model[kColBins][3]{};
            const double* __restrict sh_fit = D.shapes[fit.index];
            for (int b = 0; b < kColBins; ++b) {
                for (int c = 0; c < 3; ++c) model[b][c] = fit.lo[c] + sh_fit[b] * fit.amp[c];
            }

            double ra[kColBins][3]{}, rb[kColBins][3]{}, got[kColBins][3]{};
            smoothed_orth_residual_65(zo0, wo0, model, 2.1, axis, ra);
            smoothed_orth_residual_65(zo1, wo1, model, 2.1, axis, rb);
            smoothed_orth_residual_65(vb, wb, model, 1.6, axis, got);

            double raw_pow[kColBins]{}, raw_var[kColBins]{}, power[kColBins]{}, variance[kColBins]{};
            std::array<double, kColBins> wsum_sorted{};
            for (int b = 0; b < kColBins; ++b) {
                raw_pow[b] = ra[b][0] * rb[b][0] + ra[b][1] * rb[b][1] + ra[b][2] * rb[b][2];
                const double d0 = ra[b][0] - rb[b][0];
                const double d1 = ra[b][1] - rb[b][1];
                const double d2 = ra[b][2] - rb[b][2];
                raw_var[b] = 0.25 * (d0 * d0 + d1 * d1 + d2 * d2);
                wsum_sorted[size_t(b)] = w_tot[b][0] + w_tot[b][1] + w_tot[b][2];
            }
            gauss1d_65(raw_pow, power, 2.4, true);    // mode="reflect"
            gauss1d_65(raw_var, variance, 2.4, true); // mode="reflect"
            std::nth_element(wsum_sorted.begin(), wsum_sorted.begin() + (kColBins / 2), wsum_sorted.end());
            const double med_wsum = wsum_sorted[kColBins / 2];
            const double floor_v = loc_mean_noise / std::max(4.0, med_wsum * 3.0);

            double target[kColBins][3]{};
            for (int b = 0; b < kColBins; ++b) {
                const double sig = std::max(0.0, power[b] - floor_v);
                const double rel = sig / (sig + variance[b] + floor_v);
                for (int c = 0; c < 3; ++c) target[b][c] = 0.5 * (ra[b][c] + rb[b][c]) * rel;
            }

            // Whole-edge matched-integral protection for genuine 3rd-ink & physical optical CA
            double p_g2 = 0.0, score_a = 0.0, score_b = 0.0, g2_var_sum = 0.0;
            for (int b = 0; b < kColBins; ++b) {
                if (std::fabs(D.grid65[b] - fit.centre) >= 4.5) continue;
                for (int c = 0; c < 3; ++c) {
                    const double g = got[b][c];
                    p_g2 += g * g;
                    score_a += g * ra[b][c];
                    score_b += g * rb[b][c];
                    const double var_bc = std::max(loc_noise[c], 1e-9) * 2.0 / std::max(1.0, w_tot[b][c]);
                    g2_var_sum += g * g * var_bc;
                }
            }
            const double diff_ab = score_a - score_b;
            const double se = std::sqrt(6.0 * g2_var_sum + diff_ab * diff_ab);
            const double snr = std::max(0.0, std::min(score_a, score_b)) / std::max(1e-10, se);
            const double ratio_snr = 2.0 / std::max(2.0, snr);
            const double prob_prot = detail::clamp_v(1.0 - ratio_snr * ratio_snr, 0.0, 1.0);
            const double relative = std::min(score_a, score_b) / std::max(1e-12, p_g2);
            const double protect = prob_prot * detail::clamp_v((relative - 0.18) / 0.45, 0.0, 1.0);

            double required[kColBins][3]{};
            for (int b = 0; b < kColBins; ++b) {
                for (int c = 0; c < 3; ++c) {
                    const double tgt = target[b][c] + protect * (got[b][c] - target[b][c]);
                    required[b][c] = tgt - got[b][c];
                }
            }

            ColPatch& cp = col_patches[ci];
            cp.valid = true;
            cp.yso = yso; cp.yeo = yeo; cp.xso = xso; cp.xeo = xeo;
            cp.wq.assign(psz, 0.0f);
            cp.adj3.assign(psz * 3u, 0.0f);

            const double rad = 3.0 * std::max(0.6, fit.sigma);
            const double inv_rad = 1.0 / rad;
            for (int ry = 0; ry < ph; ++ry) {
                for (int rx = 0; rx < pw; ++rx) {
                    const size_t p = size_t(ry) * size_t(pw) + size_t(rx);
                    const float d = do_patch[p];
                    const float t = to_patch[p];
                    if (std::fabs(d) >= 7.5f || std::fabs(t) >= 11.5f) continue;
                    const double field = cos2_half_pi_d(double(d) * (kPi / 15.0)) *
                                         cos2_half_pi_d(double(t) * (kPi / 23.0));
                    const double dr = double(d) * inv_rad;
                    const double dr2 = dr * dr;
                    const double shape = std::exp(-0.5 * dr2 * dr2);
                    const float wq = float(field * shape * q);
                    if (wq <= 0.0f) continue;

                    const double u = detail::clamp_v((double(d) + 8.0) * 4.0, 0.0, double(kColBins - 1));
                    const int i0 = std::min(int(u), kColBins - 2);
                    const double frac = u - double(i0);
                    cp.wq[p] = wq;
                    for (int c = 0; c < 3; ++c) {
                        const double adj = (1.0 - frac) * required[i0][c] + frac * required[i0 + 1][c];
                        cp.adj3[p * 3u + size_t(c)] = wq * float(adj);
                    }
                }
            }
        }
        }
    };

    const int eff_it = std::min<int>(std::max(1, inner_threads), int(std::max<size_t>(1u, n_ch / 16u)));
    if (eff_it <= 1) {
        eval_col_range(0, n_ch);
    } else {
        std::vector<hqp::Thread> pool;
        pool.reserve(size_t(eff_it - 1));
        for (int t = 1; t < eff_it; ++t) {
            pool.emplace_back(eval_col_range, (n_ch * size_t(t)) / size_t(eff_it), (n_ch * size_t(t + 1)) / size_t(eff_it));
        }
        eval_col_range(0, n_ch / size_t(eff_it));
        for (auto& th : pool) th.join();
    }

    for (size_t ci = 0; ci < n_ch; ++ci) {
        const auto& cp = col_patches[ci];
        if (!cp.valid) continue;
        ++out_accepted;
        const int ph = cp.yeo - cp.yso, pw = cp.xeo - cp.xso;
        for (int ry = 0; ry < ph; ++ry) {
            float* __restrict orow = out_acc.data() + size_t(cp.yso + ry) * size_t(Wo) * 3u;
            float* __restrict wrow = weight.data() + size_t(cp.yso + ry) * size_t(Wo);
            for (int rx = 0; rx < pw; ++rx) {
                const size_t p = size_t(ry) * size_t(pw) + size_t(rx);
                const float wq = cp.wq[p];
                if (wq <= 0.0f) continue;
                float* __restrict op = orow + size_t(cp.xso + rx) * 3u;
                op[0] += cp.adj3[p * 3u + 0];
                op[1] += cp.adj3[p * 3u + 1];
                op[2] += cp.adj3[p * 3u + 2];
                wrow[cp.xso + rx] += wq;
            }
        }
    }

    if (out_accepted == 0) return;

    for (size_t p = 0; p < no; ++p) {
        const float inv_w = 1.0f / std::max(1.0f, weight[p]);
        out_acc[p * 3u + 0] *= inv_w;
        out_acc[p * 3u + 1] *= inv_w;
        out_acc[p * 3u + 2] *= inv_w;
    }

    // Reflected Gaussian DC subtraction (12 * scale, truncate = 3.0) -> exact zero mean drift per channel
    std::vector<float> dc_blur(no3);
    gaussian_filter_hwc3_reflect(out_acc.data(), dc_blur.data(), Ho, Wo, 12.0 * double(scale), 3.0, scratch_a, scratch_b);
    for (size_t i = 0; i < no3; ++i) {
        sharp_io[i] += out_acc[i] - dc_blur[i];
    }
}

struct TileWorkspace {
    std::vector<float> m0, m1, m2, m3;
    std::vector<float> z0, z1, z2, z3;
    std::vector<uint8_t> nz_q;
    std::vector<uint64_t> nz_bits_all, nz_bits_don;
    std::vector<float> pilot;
    std::vector<float> base_tile;
    std::vector<float> sharp_tile;
    std::vector<float> shape_conf;
    std::vector<float> scratch_a, scratch_b;
    LatticeScratch lsc;
    Step2Scratch s2;
};

// Transport a reproducible AC update along the colour direction already
// resolved at this coordinate. The channel-wise residual splats can otherwise
// dephase a shared carrier: different CFA phases have different aliasing.
// An independent colour component, or a different texture in another shutter,
// leaves the usual three-channel residual estimate active.
struct NativeResidualAxis {
    float v[3]{},weight=0.f;
};
inline bool native_residual_axes(const float* pre,int h,int w,const nj_col::TextureWitness1x& evidence,
                                 int origin_y,int origin_x,std::vector<NativeResidualAxis>& axes) {
    constexpr int B=8;
    const int ny=(h+B-1)/B,nx=(w+B-1)/B;
    axes.assign(size_t(ny)*nx,{});
    bool used=false;
    for(int gy=0;gy<ny;++gy)for(int gx=0;gx<nx;++gx){
        const float q=evidence.at(origin_y+gy*B+B/2,origin_x+gx*B+B/2);
        if(q<=0.f)continue;
        double K[3][3]{};
        for(int y=std::max(1,gy*B-3);y<std::min(h-1,gy*B+11);y+=2){
            for(int x=std::max(1,gx*B-3);x<std::min(w-1,gx*B+11);x+=2){
                const float* p=pre+(size_t(y)*w+x)*3;float u[3];
                for(int c=0;c<3;++c)u[c]=p[c]-.25f*(p[c-3]+p[c+3]+p[c-3*w]+p[c+3*w]);
                for(int c=0;c<3;++c)for(int b=0;b<3;++b)K[c][b]+=double(u[c])*u[b];
            }
        }
        const double tr=K[0][0]+K[1][1]+K[2][2];
        if(tr<=1e-18)continue;
        int k=0;for(int c=1;c<3;++c)if(K[c][c]>K[k][k])k=c;
        double v[]={K[k][0],K[k][1],K[k][2]},lambda=0.;
        for(int it=0;it<4;++it){
            double z[3];for(int c=0;c<3;++c)z[c]=K[c][0]*v[0]+K[c][1]*v[1]+K[c][2]*v[2];
            lambda=std::sqrt(z[0]*z[0]+z[1]*z[1]+z[2]*z[2]);
            for(int c=0;c<3;++c)v[c]=z[c]/std::max(1e-36,lambda);
        }
        auto& a=axes[size_t(gy)*nx+gx];
        a.weight=q*float(std::clamp((lambda/tr-.5)/.4,0.,1.));
        for(int c=0;c<3;++c)a.v[c]=float(v[c]);
        used|=a.weight>0.f;
    }
    return used;
}
inline void project_native_residual(float* post,const float* pre,int h,int w,
                                    const std::vector<NativeResidualAxis>& axes){
    constexpr int B=8;
    const int ny=(h+B-1)/B,nx=(w+B-1)/B;
    for(int y=0;y<h;++y){
        const float gy=std::clamp((y+.5f)/B-.5f,0.f,float(ny-1));
        const int iy=int(gy),iy1=std::min(iy+1,ny-1);const float fy=gy-iy;
        for(int x=0;x<w;++x){
            const float gx=std::clamp((x+.5f)/B-.5f,0.f,float(nx-1));
            const int ix=int(gx),ix1=std::min(ix+1,nx-1);const float fx=gx-ix;
            const NativeResidualAxis* nb[]={&axes[iy*nx+ix],&axes[iy*nx+ix1],&axes[iy1*nx+ix],&axes[iy1*nx+ix1]};
            const float wt[]={(1.f-fy)*(1.f-fx)*nb[0]->weight,(1.f-fy)*fx*nb[1]->weight,
                              fy*(1.f-fx)*nb[2]->weight,fy*fx*nb[3]->weight};
            if(wt[0]+wt[1]+wt[2]+wt[3]<=0.f)continue;
            const size_t i=(size_t(y)*w+x)*3;const float d[]={post[i]-pre[i],post[i+1]-pre[i+1],post[i+2]-pre[i+2]};
            for(int j=0;j<4;++j){
                const float* v=nb[j]->v;const float dot=d[0]*v[0]+d[1]*v[1]+d[2]*v[2];
                for(int c=0;c<3;++c)post[i+c]+=wt[j]*(dot*v[c]-d[c]);
            }
        }
    }
}

} // namespace detail

// Direct bank-level entry point (exact C++ port of joint_sharp.restore(data, scale, base))
inline RestoreStats restore_from_bank(
    const float* m0, const float* m1, const float* m2,
    const float* z0, const float* z1, const float* z2,
    int H1, int W1, int scale, const double noise2[3],
    const float* base_in, float* out_rgb,
    int global_y0 = 0, int global_x0 = 0, int full_H1 = 0, int full_W1 = 0,
    detail::TileWorkspace* ext_ws = nullptr,
    int inner_threads = 1,
    double read_var = 0.0, double shot_gain = 0.0,
    const nj_col::TextureWitness1x* witness=nullptr,int witness_y=0,int witness_x=0,bool ff_native_splats=false,bool ff_native_input=false
) {
    const auto t0 = std::chrono::steady_clock::now();
    RestoreStats st{};
    if (H1 <= 0 || W1 <= 0 || (scale != 1 && scale != 2)) return st;

    detail::TileWorkspace local_ws;
    detail::TileWorkspace& ws = ext_ws ? *ext_ws : local_ws;

    const int Hq = H1 * detail::kQ;
    const int Wq = W1 * detail::kQ;
    const int Ho = H1 * scale;
    const int Wo = W1 * scale;
    const int qwords = (Wq + 63) >> 6;
    const size_t nq = size_t(Hq) * size_t(Wq);
    const size_t nq3 = nq * 3u;
    const size_t no3 = size_t(Ho) * size_t(Wo) * 3u;

    const size_t sn=ff_native_input?size_t(H1)*W1*3:nq3;
    ws.m3.resize(sn);
    ws.z3.resize(sn);
    ws.nz_q.resize(ff_native_input?0:nq);
    ws.nz_bits_all.assign(size_t(Hq) * size_t(qwords), 0u);
    ws.nz_bits_don.assign(size_t(Hq) * size_t(qwords), 0u);
    const int f2stride=ff_native_input?4:1;
    for (int yq = 0; yq < Hq; yq+=f2stride) {
        uint8_t* __restrict nzr=ff_native_input?nullptr:ws.nz_q.data()+size_t(yq)*Wq;
        uint64_t* __restrict b_all = ws.nz_bits_all.data() + size_t(yq) * size_t(qwords);
        uint64_t* __restrict b_don = ws.nz_bits_don.data() + size_t(yq) * size_t(qwords);
        const size_t row_base = size_t(yq) * size_t(Wq) * 3u;
        for (int xq = 0; xq < Wq; xq+=f2stride) {
            const size_t i=ff_native_input?(size_t(yq/4)*W1+xq/4)*3:row_base+size_t(xq)*3;const size_t fi=i;
            const float f0_0 = m0[fi], f0_1 = m0[fi + 1], f0_2 = m0[fi + 2];
            const float f1_0 = m1[fi], f1_1 = m1[fi + 1], f1_2 = m1[fi + 2];
            const float a0 = m2[fi], a1 = m2[fi + 1], a2 = m2[fi + 2];
            ws.m3[i] = f0_0 + f1_0 + a0;
            ws.m3[i + 1] = f0_1 + f1_1 + a1;
            ws.m3[i + 2] = f0_2 + f1_2 + a2;
            ws.z3[i] = z0[fi] + z1[fi] + z2[fi];
            ws.z3[i + 1] = z0[fi + 1] + z1[fi + 1] + z2[fi + 1];
            ws.z3[i + 2] = z0[fi + 2] + z1[fi + 2] + z2[fi + 2];
            const uint8_t m_bits = uint8_t(
                (((f0_0 + f0_1 + f0_2) > 0.0f) ? 1u : 0u) |
                (((f1_0 + f1_1 + f1_2) > 0.0f) ? 2u : 0u) |
                (((a0 + a1 + a2) > 0.0f) ? 4u : 0u));
            if(nzr)nzr[xq]=m_bits;
            if (m_bits != 0u) {
                const uint64_t bit = uint64_t(1) << (xq & 63);
                b_all[xq >> 6] |= bit;
                if ((m_bits & 3u) != 0u) b_don[xq >> 6] |= bit;
            }
        }
    }

    // Splat coordinates establish support: skip zeros only when EVERY fold
    // is native-aligned. Bits here are built from nonnegative physical mass.
    const bool ff_grid=scale==1 && ff_native_splats;
    auto &fc=ws.lsc;fc.ff_compact=ff_grid;
    fc.dense_key[0]=m0;fc.dense_key[1]=m1;fc.dense_key[2]=ws.m3.data();
    std::fill_n(fc.dense_sig,3,-1.);
    if(ff_grid){
        const float* mm[]={m0,m1,ws.m3.data()},*zz[]={z0,z1,ws.z3.data()};
        for(int j=0;j<3;j++){
            auto &b=fc.ff_bank[j];b.geo.clear();b.h=H1;b.w=W1;b.m.resize(size_t(H1)*W1*3);b.z.resize(b.m.size());fc.ff_id[j]=mm[j];
            for(int y=0;y<H1;y++)for(int x=0;x<W1;x++){
                const size_t o=(size_t(y)*W1+x)*3,i=(size_t(4*y)*Wq+4*x)*3;
                for(int c=0;c<3;c++){const size_t si=ff_native_input?o:i;b.m[o+c]=mm[j][si+c];b.z[o+c]=zz[j][si+c];}
            }
        }
    }
#ifdef FF_SUBPROFILE
    std::fprintf(stderr,"[ffgrid] %d\n",int(ff_grid));
#endif
    ws.pilot.resize(size_t(H1) * size_t(W1) * 3u);
    detail::lattice_hwc3(ws.m3.data(), ws.z3.data(), Hq, Wq, 1.05, 1, false, ws.pilot.data(), ws.lsc);

    const double sigma = (scale == 1) ? 0.75 : 0.63;
    const float* use_base = base_in;
    if (!use_base) {
        ws.base_tile.resize(no3);
        detail::lattice_hwc3(ws.m3.data(), ws.z3.data(), Hq, Wq, sigma, scale, true, ws.base_tile.data(), ws.lsc);
        use_base = ws.base_tile.data();
    }

    const auto proposals = detail::find_proposals(
        ws.pilot.data(), H1, W1, global_y0, global_x0,
        full_H1 > 0 ? full_H1 : H1, full_W1 > 0 ? full_W1 : W1,
        ws.scratch_a, ws.scratch_b);
    st.tiles = 1;
    st.proposals = proposals.size();

    ws.shape_conf.resize(no3);
    std::vector<detail::M5ColHist> joint_hist(proposals.size());
    detail::run_step1_sharp_physical(
        use_base, Ho, Wo, scale, m0, m1, m2, z0, z1, z2, ws.nz_bits_all.data(), qwords, Hq, Wq, noise2, proposals,
        out_rgb, ws.shape_conf.data(), st.step1_fits, st.ridge_fits, inner_threads, read_var, shot_gain,ff_native_input,&joint_hist);

    std::vector<detail::NativeResidualAxis> native_axes;
    const bool project=scale==1 && witness && witness->n>=2 &&
        detail::native_residual_axes(out_rgb,Ho,Wo,*witness,witness_y,witness_x,native_axes);
    // After proposal generation the same-size 1x pilot is free.
    if(project)std::copy_n(out_rgb,no3,ws.pilot.data());
    detail::run_step2_joint_residual(
        out_rgb, ws.shape_conf.data(), Ho, Wo, scale,
        m0, m1, ws.m3.data(), z0, z1, ws.z3.data(), ws.nz_q.data(), Hq, Wq, sigma,
        ws.s2, ws.lsc, ws.scratch_a, ws.scratch_b);
    if(project)detail::project_native_residual(out_rgb,ws.pilot.data(),Ho,Wo,native_axes);

    detail::run_step3_colour_path(
        out_rgb, Ho, Wo, scale, m0, m1, z0, z1, ws.nz_bits_don.data(), qwords, Hq, Wq, noise2, proposals,
        ws.scratch_a, ws.scratch_b, st.colour_fits, inner_threads, read_var, shot_gain,ff_native_input,&joint_hist);

    double sq_sum = 0.0;
    double mean_d[3]{};
    constexpr float kOneDn = 1.0f / 15375.0f;
    for (size_t p = 0; p < size_t(Ho) * size_t(Wo); ++p) {
        for (int c = 0; c < 3; ++c) {
            const double d = double(out_rgb[p * 3u + c]) - double(use_base[p * 3u + c]);
            sq_sum += d * d;
            mean_d[c] += d;
            if (std::fabs(float(d)) > kOneDn) ++st.changed_over_1dn;
        }
    }
    st.total_samples = no3;
    st.rms_update = std::sqrt(sq_sum / double(std::max<size_t>(1, no3)));
    const double n_pix = double(std::max<size_t>(1, size_t(Ho) * size_t(Wo)));
    st.max_abs_mean_drift = std::max({std::fabs(mean_d[0]), std::fabs(mean_d[1]), std::fabs(mean_d[2])}) / n_pix;
    st.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

// Compute camera-linear anchor median per CFA channel for noise2[3] = max(1e-9, read_var + shot * max(0, med_c))
inline std::array<double, 3> estimate_anchor_channel_noise2(
    const float* anchor_raw, int H1, int W1, int band_y,
    const uint8_t (&cfa6x6)[6][6], float sat0, double read_var, double shot_gain
) {
    std::array<double, 3> noise2 = {
        std::max(1e-9, read_var), std::max(1e-9, read_var), std::max(1e-9, read_var)
    };
    if (!anchor_raw || H1 <= 0 || W1 <= 0) return noise2;

    const size_t total_px = size_t(H1) * size_t(W1);
    const int step = heraw_cfa::CfaSpec::supercell_stride(total_px, 262144u);
    std::vector<float> vals[3];
    for (int c = 0; c < 3; ++c) vals[c].reserve(total_px / size_t(2 * step * step) + 64u);

    const int by6 = ((band_y % 6) + 6) % 6;
    for (int r = 0; r < H1; r += step) {
        const uint8_t* rcfa = cfa6x6[(r + by6) % 6];
        const float* row = anchor_raw + size_t(r) * size_t(W1);
        for (int c = 0; c < W1; c += step) {
            const float v = row[c];
            if (std::isfinite(v) && v > -0.08f && v < sat0) {
                const uint8_t ch = rcfa[c % 6];
                if (ch < 3u) vals[ch].push_back(v);
            }
        }
    }
    for (int c = 0; c < 3; ++c) {
        double med = 0.0;
        if (!vals[c].empty()) {
            const size_t n = vals[c].size();
            const size_t mid = n / 2u;
            std::nth_element(vals[c].begin(), vals[c].begin() + ptrdiff_t(mid), vals[c].end());
            med = double(vals[c][mid]);
            if ((n & 1u) == 0u && mid > 0u) {
                const float lo = *std::max_element(vals[c].begin(), vals[c].begin() + ptrdiff_t(mid));
                med = 0.5 * (double(lo) + med);
            }
        }
        noise2[size_t(c)] = std::max(1e-9, read_var + shot_gain * std::max(0.0, med));
    }
    return noise2;
}

// Tiled, strictly memory-bounded C++ photography restoration on pre-recenter point grid
inline RestoreStats restore_band(
    float* band_rgb, int sub_H1, int W1, int scale,
    int band_y, int full_H1, int full_W1,
    int core_y0_1x, int core_y1_1x, int core_x0_1x, int core_x1_1x,
    const uint8_t (&cfa6x6)[6][6],
    const std::vector<std::vector<float>>& raw_frames,
    const std::vector<std::vector<float>>& flows_fy,
    const std::vector<std::vector<float>>& flows_fx,
    const std::vector<std::vector<float>>& mw_half,
    const std::vector<uint8_t>* dup_exposure,
    const float* sat_levels,
    const std::vector<float>* frame_rel_weights,
    const std::array<double, 3>& noise2_rgb,
    const float lca_coeffs[4],
    const std::vector<float>& frame_ois_shifts,
    float opt_cy_1x, float opt_cx_1x, float inv_opt_r_1x,
    int n_threads, double mem_budget_gb,
    float grid_offset_1x = 0.0f,
    const uint8_t* completion_mask_1x = nullptr,
    double read_var = 0.0, double shot_gain = 0.0
) {
    const auto t0 = std::chrono::steady_clock::now();
    RestoreStats out_st{};
    if (!band_rgb || sub_H1 < 19 || W1 < 19 || (scale != 1 && scale != 2) || raw_frames.size() < 3u) {
        return out_st;
    }

    const int cy0 = detail::clamp_v(core_y0_1x, 0, sub_H1);
    const int cy1 = detail::clamp_v(core_y1_1x, cy0, sub_H1);
    const int cx0 = detail::clamp_v(core_x0_1x, 0, W1);
    const int cx1 = detail::clamp_v(core_x1_1x, cx0, W1);
    if (cy1 <= cy0 || cx1 <= cx0) return out_st;

    const int sub_Hh = sub_H1 / 2;
    const int Wh = W1 / 2;
    const size_t n1_band = size_t(sub_H1) * size_t(W1);
    const size_t nh_band = size_t(sub_Hh) * size_t(Wh);
    if (raw_frames[0].size() != n1_band) return out_st;
    const nj_col::TextureWitness1x witness(scale==1?sub_H1:0,W1,cfa6x6,raw_frames,flows_fy,flows_fx,dup_exposure);

    struct FrameEntry {
        int idx = 0;
        int fold = 2;
        float sat = 0.985f;
        float rel_w = 1.0f;
        bool const_flow = true;
        float min_dy = 0.0f, max_dy = 0.0f;
        float min_dx = 0.0f, max_dx = 0.0f;
        bool unit_mw = true;
        float ois[4]{};
    };

    std::vector<FrameEntry> active_frames;
    active_frames.reserve(raw_frames.size());
    int comp_ord = 0;
    int fold_counts[3]{};

    for (size_t j = 0; j < raw_frames.size(); ++j) {
        if (j > 0 && dup_exposure && j < dup_exposure->size() && (*dup_exposure)[j]) continue;
        if (raw_frames[j].size() != n1_band) continue;
        FrameEntry fe;
        fe.idx = int(j);
        fe.fold = (j == 0) ? 2 : (comp_ord++ % 2);
        fe.sat = sat_levels ? sat_levels[j] : 0.985f;
        fe.rel_w = (frame_rel_weights && j < frame_rel_weights->size()) ? (*frame_rel_weights)[j] : 1.0f;
        if (frame_ois_shifts.size() >= (j + 1u) * 4u) {
            for (int k = 0; k < 4; ++k) fe.ois[k] = frame_ois_shifts[j * 4u + size_t(k)];
        }
        if (j > 0 && j < flows_fy.size() && j < flows_fx.size() &&
            flows_fy[j].size() == nh_band && flows_fx[j].size() == nh_band && nh_band > 0u) {
            const float fy0 = 2.0f * flows_fy[j][0];
            const float fx0 = 2.0f * flows_fx[j][0];
            fe.min_dy = fe.max_dy = fy0;
            fe.min_dx = fe.max_dx = fx0;
            for (size_t i = 1; i < nh_band; ++i) {
                const float dy = 2.0f * flows_fy[j][i];
                const float dx = 2.0f * flows_fx[j][i];
                if (!std::isfinite(dy + dx)) continue;
                fe.min_dy = std::min(fe.min_dy, dy);
                fe.max_dy = std::max(fe.max_dy, dy);
                fe.min_dx = std::min(fe.min_dx, dx);
                fe.max_dx = std::max(fe.max_dx, dx);
            }
            fe.const_flow = (std::fabs(fe.max_dy - fe.min_dy) < 1e-6f &&
                             std::fabs(fe.max_dx - fe.min_dx) < 1e-6f);
        }
        if (j > 0 && j < mw_half.size() && mw_half[j].size() == nh_band) {
            for (float v : mw_half[j]) {
                if (!(v >= 0.9999f)) { fe.unit_mw = false; break; }
            }
        }
        ++fold_counts[fe.fold];
        active_frames.push_back(fe);
    }

    if (fold_counts[0] < 1 || fold_counts[1] < 1 || fold_counts[2] < 1) {
        return out_st;
    }

    const float lca0 = lca_coeffs ? lca_coeffs[0] : 0.0f;
    const float lca1 = lca_coeffs ? lca_coeffs[1] : 0.0f;
    const float lca2 = lca_coeffs ? lca_coeffs[2] : 0.0f;
    const float lca3 = lca_coeffs ? lca_coeffs[3] : 0.0f;
    const bool has_lca = (std::fabs(lca0) + std::fabs(lca1) + std::fabs(lca2) + std::fabs(lca3)) > 1e-8f;
    const float max_lca_px = has_lca
        ? (0.5f * float(std::max(full_H1 > 0 ? full_H1 : sub_H1, full_W1 > 0 ? full_W1 : W1)) *
           std::max(std::fabs(lca0) + 2.0f * std::fabs(lca1), std::fabs(lca2) + 2.0f * std::fabs(lca3)))
        : 0.0f;

    // Strictly bounded balanced tile geometry: <= 256x256 core + 40 halo (<= 336x336 1x -> <= 1344x1344 Q=4)
    const int kTileCore = (mem_budget_gb <= 0.25) ? 128 : 256;
    constexpr int kHalo1x = 40;
    const int ny_tiles = std::max(1, (cy1 - cy0 + kTileCore - 1) / kTileCore);
    const int nx_tiles = std::max(1, (cx1 - cx0 + kTileCore - 1) / kTileCore);

    struct TileJob { int y0, y1, x0, x1, sy, ey, sx, ex; };
    std::vector<TileJob> tiles;
    tiles.reserve(size_t(ny_tiles) * size_t(nx_tiles));
    for (int tiy = 0; tiy < ny_tiles; ++tiy) {
        const int ty = cy0 + ((cy1 - cy0) * tiy) / ny_tiles;
        const int ty1 = cy0 + ((cy1 - cy0) * (tiy + 1)) / ny_tiles;
        const int sy = std::max(0, ty - kHalo1x);
        const int ey = std::min(sub_H1, ty1 + kHalo1x);
        for (int tix = 0; tix < nx_tiles; ++tix) {
            const int tx = cx0 + ((cx1 - cx0) * tix) / nx_tiles;
            const int tx1 = cx0 + ((cx1 - cx0) * (tix + 1)) / nx_tiles;
            const int sx = std::max(0, tx - kHalo1x);
            const int ex = std::min(W1, tx1 + kHalo1x);
            if (ty1 > ty && tx1 > tx && ey - sy >= 19 && ex - sx >= 19) {
                tiles.push_back({ty, ty1, tx, tx1, sy, ey, sx, ex});
            }
        }
    }
    if (tiles.empty()) return out_st;

    // Snapshot immutable pre-restore band RGB across union of tile halos so overlapping tiles read untouched base
    int snap_y0 = sub_H1, snap_y1 = 0, snap_x0 = W1, snap_x1 = 0;
    for (const auto& t : tiles) {
        snap_y0 = std::min(snap_y0, t.sy);
        snap_y1 = std::max(snap_y1, t.ey);
        snap_x0 = std::min(snap_x0, t.sx);
        snap_x1 = std::max(snap_x1, t.ex);
    }
    const int snap_ho = (snap_y1 - snap_y0) * scale;
    const int snap_wo = (snap_x1 - snap_x0) * scale;
    const int Wo_band = W1 * scale;
    std::vector<float> base_snap;
    const float* snap_ptr = band_rgb;
    int snap_stride_w = Wo_band;
    int snap_off_y = 0, snap_off_x = 0;
    if (tiles.size() > 1u) {
        base_snap.resize(size_t(snap_ho) * size_t(snap_wo) * 3u);
        for (int r = 0; r < snap_ho; ++r) {
            std::memcpy(
                base_snap.data() + size_t(r) * size_t(snap_wo) * 3u,
                band_rgb + (size_t(snap_y0 * scale + r) * size_t(Wo_band) + size_t(snap_x0 * scale)) * 3u,
                size_t(snap_wo) * 3u * sizeof(float));
        }
        snap_ptr = base_snap.data();
        snap_stride_w = snap_wo;
        snap_off_y = snap_y0 * scale;
        snap_off_x = snap_x0 * scale;
    }

    const int by6 = ((band_y % 6) + 6) % 6;
    auto bilerp_half = [&](const float* p, float hy, float hx) noexcept -> float {
        if (sub_Hh <= 0 || Wh <= 0) return 1.0f;
        const float yc = detail::clamp_v(hy, 0.0f, float(std::max(0, sub_Hh - 1)));
        const float xc = detail::clamp_v(hx, 0.0f, float(std::max(0, Wh - 1)));
        const int r0 = int(yc), c0 = int(xc);
        const int r1 = std::min(r0 + 1, std::max(0, sub_Hh - 1));
        const int c1 = std::min(c0 + 1, std::max(0, Wh - 1));
        const float ty = yc - float(r0), tx = xc - float(c0);
        return (1.0f - ty) * ((1.0f - tx) * p[size_t(r0) * Wh + c0] + tx * p[size_t(r0) * Wh + c1]) +
               ty * ((1.0f - tx) * p[size_t(r1) * Wh + c0] + tx * p[size_t(r1) * Wh + c1]);
    };

    auto invert_flow_px = [&](int fidx, float sr, float sc_x, float& yb, float& xb) noexcept {
        yb = sr; xb = sc_x;
        if (fidx <= 0 || sub_Hh <= 0 || Wh <= 0) return;
        const float* py = flows_fy[size_t(fidx)].data();
        const float* px = flows_fx[size_t(fidx)].data();
        const float h_max = float(std::max(0, sub_Hh - 1));
        const float w_max = float(std::max(0, Wh - 1));
        int prev_r = -1, prev_c = -1;
        float py00 = 0.0f, py01 = 0.0f, py10 = 0.0f, py11 = 0.0f;
        float px00 = 0.0f, px01 = 0.0f, px10 = 0.0f, px11 = 0.0f;
        for (int k = 0; k < 5; ++k) {
            const float y = detail::clamp_v(0.5f * yb, 0.0f, h_max);
            const float x = detail::clamp_v(0.5f * xb, 0.0f, w_max);
            const int r = int(y), c = int(x);
            if (r != prev_r || c != prev_c) {
                prev_r = r; prev_c = c;
                const int r1 = std::min(r + 1, std::max(0, sub_Hh - 1));
                const int c1 = std::min(c + 1, std::max(0, Wh - 1));
                const size_t i00 = size_t(r) * Wh + c, i01 = size_t(r) * Wh + c1;
                const size_t i10 = size_t(r1) * Wh + c, i11 = size_t(r1) * Wh + c1;
                py00 = py[i00]; py01 = py[i01]; py10 = py[i10]; py11 = py[i11];
                px00 = px[i00]; px01 = px[i01]; px10 = px[i10]; px11 = px[i11];
            }
            const float ty = y - float(r), tx = x - float(c);
            const float dy = (1.0f - ty) * ((1.0f - tx) * py00 + tx * py01) +
                             ty * ((1.0f - tx) * py10 + tx * py11);
            const float dx = (1.0f - ty) * ((1.0f - tx) * px00 + tx * px01) +
                             ty * ((1.0f - tx) * px10 + tx * px11);
            const float yy=sr-2.0f*dy,xx=sc_x-2.0f*dx;
            if(std::bit_cast<uint32_t>(yy)==std::bit_cast<uint32_t>(yb) &&
               std::bit_cast<uint32_t>(xx)==std::bit_cast<uint32_t>(xb)) break;
            yb=yy;xb=xx;
        }
    };

    const int max_mem_workers = (mem_budget_gb <= 0.75)
        ? 1
        : std::max(1, int(std::floor((mem_budget_gb * 1024.0) / 180.0)));
    const int eff_nt = std::min({std::max(1, n_threads), max_mem_workers, int(tiles.size())});
    const int inner_nt = std::max(1, n_threads / eff_nt);

    std::atomic<size_t> next_tile{0};
    std::vector<RestoreStats> worker_stats(static_cast<size_t>(eff_nt));
    std::vector<detail::TileWorkspace> worker_ws(static_cast<size_t>(eff_nt));

    auto run_worker = [&](int wid) {
        auto& ws = worker_ws[size_t(wid)];
        RestoreStats loc_st{};
        std::vector<float> tile_in, tile_out;

        while (true) {
            const size_t ti = next_tile.fetch_add(1u, std::memory_order_relaxed);
            if (ti >= tiles.size()) break;
            const auto& tl = tiles[ti];
            const int th = tl.ey - tl.sy;
            const int tw = tl.ex - tl.sx;
            const int Hq = th * detail::kQ;
            const int Wq = tw * detail::kQ;
            const int Ho = th * scale;
            const int Wo = tw * scale;
            const size_t nq3 = size_t(Hq) * size_t(Wq) * 3u;
            const size_t no3 = size_t(Ho) * size_t(Wo) * 3u;

            bool ff_native_input=scale==1;
            const size_t ff_in_size=ff_native_input?size_t(th)*tw*3:nq3;
            ws.m0.assign(ff_in_size, 0.0f);
            ws.m1.assign(ff_in_size, 0.0f);
            ws.m2.assign(ff_in_size, 0.0f);
            ws.z0.assign(ff_in_size, 0.0f);
            ws.z1.assign(ff_in_size, 0.0f);
            ws.z2.assign(ff_in_size, 0.0f);

            float* m_ptrs[3] = {ws.m0.data(), ws.m1.data(), ws.m2.data()};
            float* z_ptrs[3] = {ws.z0.data(), ws.z1.data(), ws.z2.data()};

            bool ff_native_splats=true;
#if defined(__aarch64__) && defined(HQ_FROZEN_M1_ARITHMETIC)
            struct Map4{int f=-1,y=-1,x=-8;float yy[4]{},xx[4]{};} cached4;
            auto photo_map=[&](int f,int y,int x,float& yy,float& xx){
                if(y>=0&&y<sub_H1&&x>=0&&(x|3)<W1){
                    const int start=x&~3;
                    if(cached4.f!=f||cached4.y!=y||cached4.x!=start){
                        cached4.f=f;cached4.y=y;cached4.x=start;
                        detail::sensor_inverse4(flows_fy[f].data(),flows_fx[f].data(),sub_Hh,Wh,float(y),float(start),cached4.yy,cached4.xx);
                    }
                    yy=cached4.yy[x&3];xx=cached4.xx[x&3];
                }else invert_flow_px(f,float(y),float(x),yy,xx);
            };
#else
            auto photo_map=[&](int f,int y,int x,float& yy,float& xx){
                invert_flow_px(f,float(y),float(x),yy,xx);
            };
#endif

            // Populate Q=4 same-colour splat bank from raw exposures overlapping [sy, ey) x [sx, ex)
            for (const auto& fe : active_frames) {
                if(ff_native_input && grid_offset_1x==0.f && !has_lca && std::all_of(fe.ois,fe.ois+4,[](float v){return v==0.f;}) &&
                  W1<=32768 && sub_H1<=32768 && std::max({std::fabs(fe.min_dx),std::fabs(fe.max_dx),std::fabs(fe.min_dy),std::fabs(fe.max_dy)})<.0625f){
                    const float *p=raw_frames[size_t(fe.idx)].data(),*mw=(fe.idx>0&&!fe.unit_mw)?mw_half[size_t(fe.idx)].data():nullptr;
                    float *m=m_ptrs[fe.fold],*z=z_ptrs[fe.fold];
                    for(int y=tl.sy;y<tl.ey;y++){const auto *cfa=cfa6x6[(y+by6)%6];int xphase=tl.sx%6;
                        for(int x=tl.sx;x<tl.ex;x++){
                            uint8_t c=cfa[xphase];if(++xphase==6)xphase=0;const float v=p[size_t(y)*W1+x];
                            if(!std::isfinite(v)||v<=-.08f||v>=fe.sat||c>2u)continue;
                            float wt=fe.rel_w;
                            if(mw){float yy,xx;
                                if(fe.const_flow){yy=float(y)-fe.min_dy;xx=float(x)-fe.min_dx;}
                                else photo_map(fe.idx,y,x,yy,xx);
                                wt*=detail::clamp_v(bilerp_half(mw,.5f*yy,.5f*xx),0.f,1.f);if(wt<=0.f)continue;}
                            const size_t o=(size_t(y-tl.sy)*tw+x-tl.sx)*3+c;m[o]+=wt;z[o]+=wt*v;
                        }
                    }
                    continue;
                }
                const float max_ois = std::max({
                    std::fabs(fe.ois[0]), std::fabs(fe.ois[1]),
                    std::fabs(fe.ois[2]), std::fabs(fe.ois[3])
                });
                const int pad_y_lo = int(std::floor(float(tl.sy) + fe.min_dy - max_lca_px - max_ois - std::fabs(grid_offset_1x))) - 2;
                const int pad_y_hi = int(std::ceil(float(tl.ey) + fe.max_dy + max_lca_px + max_ois + std::fabs(grid_offset_1x))) + 2;
                const int pad_x_lo = int(std::floor(float(tl.sx) + fe.min_dx - max_lca_px - max_ois - std::fabs(grid_offset_1x))) - 2;
                const int pad_x_hi = int(std::ceil(float(tl.ex) + fe.max_dx + max_lca_px + max_ois + std::fabs(grid_offset_1x))) + 2;

                const int r_beg = std::max(0, pad_y_lo);
                const int r_end = std::min(sub_H1, pad_y_hi);
                const int c_beg = std::max(0, pad_x_lo);
                const int c_end = std::min(W1, pad_x_hi);
                if (r_beg >= r_end || c_beg >= c_end) continue;

                const float* __restrict rframe = raw_frames[size_t(fe.idx)].data();
                const float* __restrict mwp = (fe.idx > 0 && !fe.unit_mw) ? mw_half[size_t(fe.idx)].data() : nullptr;
                float* __restrict mf = m_ptrs[fe.fold];
                float* __restrict zf = z_ptrs[fe.fold];
                const bool has_ois_f = (max_ois > 1e-8f);

                for (int r = r_beg; r < r_end; ++r) {
                    const uint8_t* rcfa = cfa6x6[(r + by6) % 6];
                    const float* __restrict rrow = rframe + size_t(r) * size_t(W1);
                    int xphase = c_beg % 6;
                    for (int c = c_beg; c < c_end; ++c) {
                        const uint8_t ch = rcfa[xphase];
                        if (++xphase == 6) xphase = 0;
                        const float v = rrow[c];
                        if (!std::isfinite(v) || v <= -0.08f || v >= fe.sat || ch > 2u) continue;

                        float yb = float(r), xb = float(c);
                        if (fe.idx > 0) {
                            if (fe.const_flow) {
                                yb = float(r) - fe.min_dy;
                                xb = float(c) - fe.min_dx;
                            } else {
                                photo_map(fe.idx,r,c,yb,xb);
                            }
                            if (yb < -1.0f || yb > float(sub_H1) + 1.0f || xb < -1.0f || xb > float(W1) + 1.0f) continue;
                        }

                        float w = fe.rel_w;
                        if (mwp) {
                            w *= detail::clamp_v(bilerp_half(mwp, 0.5f * yb, 0.5f * xb), 0.0f, 1.0f);
                            if (w <= 0.0f) continue;
                        }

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
                            ry -= lca_dy + fe.ois[b_idx * 2];
                            rx -= lca_dx + fe.ois[b_idx * 2 + 1];
                        }
                        ry -= grid_offset_1x;
                        rx -= grid_offset_1x;

                        const int yy_q = int(std::rint(float(detail::kQ) * (ry - float(tl.sy))));
                        const int xx_q = int(std::rint(float(detail::kQ) * (rx - float(tl.sx))));
                        if (unsigned(yy_q) >= unsigned(Hq) || unsigned(xx_q) >= unsigned(Wq)) continue;

                        if(ff_native_input && ((yy_q|xx_q)&3)){
                            auto promote=[&](std::vector<float>& src){
                                auto old=std::move(src);src.assign(nq3,0.f);
                                for(int iy=0;iy<th;iy++)for(int ix=0;ix<tw;ix++){
                                    const size_t i=(size_t(iy)*tw+ix)*3,o=(size_t(iy*4)*Wq+4*ix)*3;
                                    std::memcpy(src.data()+o,old.data()+i,3*sizeof(float));
                                }
                            };
                            promote(ws.m0);promote(ws.m1);promote(ws.m2);promote(ws.z0);promote(ws.z1);promote(ws.z2);
                            m_ptrs[0]=ws.m0.data();m_ptrs[1]=ws.m1.data();m_ptrs[2]=ws.m2.data();
                            z_ptrs[0]=ws.z0.data();z_ptrs[1]=ws.z1.data();z_ptrs[2]=ws.z2.data();
                            mf=m_ptrs[fe.fold];zf=z_ptrs[fe.fold];ff_native_input=false;
                        }
                        const size_t site=ff_native_input?(size_t(yy_q/4)*tw+xx_q/4):(size_t(yy_q)*Wq+xx_q);
                        const size_t qidx=site*3+ch;
                        if((yy_q|xx_q)&3)ff_native_splats=false;
                        mf[qidx] += w;
                        zf[qidx] += w * v;
                    }
                }
            }

            tile_in.resize(no3);
            tile_out.resize(no3);
            for (int r = 0; r < Ho; ++r) {
                const int src_r = tl.sy * scale + r - snap_off_y;
                const int src_c = tl.sx * scale - snap_off_x;
                std::memcpy(
                    tile_in.data() + size_t(r) * size_t(Wo) * 3u,
                    snap_ptr + (size_t(src_r) * size_t(snap_stride_w) + size_t(src_c)) * 3u,
                    size_t(Wo) * 3u * sizeof(float));
            }

            const RestoreStats tst = restore_from_bank(
                ws.m0.data(), ws.m1.data(), ws.m2.data(),
                ws.z0.data(), ws.z1.data(), ws.z2.data(),
                th, tw, scale, noise2_rgb.data(),
                tile_in.data(), tile_out.data(),
                band_y + tl.sy, tl.sx,
                full_H1 > 0 ? full_H1 : sub_H1,
                full_W1 > 0 ? full_W1 : W1,
                &ws, inner_nt, read_var, shot_gain,&witness,tl.sy,tl.sx,ff_native_splats,ff_native_input);

            loc_st.tiles += 1u;
            loc_st.proposals += tst.proposals;
            loc_st.step1_fits += tst.step1_fits;
            loc_st.ridge_fits += tst.ridge_fits;
            loc_st.colour_fits += tst.colour_fits;

            // Write core [y0, y1) x [x0, x1) back to band_rgb, preserving completion_mask_1x if supplied
            const int wy0 = (tl.y0 - tl.sy) * scale;
            const int wy1 = (tl.y1 - tl.sy) * scale;
            const int wx0 = (tl.x0 - tl.sx) * scale;
            const int wx1 = (tl.x1 - tl.sx) * scale;
            constexpr float kOneDn = 1.0f / 15375.0f;

            for (int r = wy0; r < wy1; ++r) {
                const int band_r = tl.sy * scale + r;
                const float* __restrict srow = tile_out.data() + size_t(r) * size_t(Wo) * 3u;
                const float* __restrict brow = tile_in.data() + size_t(r) * size_t(Wo) * 3u;
                float* __restrict drow = band_rgb + size_t(band_r) * size_t(Wo_band) * 3u;
                const uint8_t* cm_row = (completion_mask_1x && scale == 1)
                    ? (completion_mask_1x + size_t(band_r) * size_t(W1))
                    : nullptr;
                for (int c = wx0; c < wx1; ++c) {
                    const int band_c = tl.sx * scale + c;
                    const uint8_t cm = cm_row ? cm_row[band_c] : 0u;
                    for (int ch = 0; ch < 3; ++ch) {
                        if (cm & (1u << ch)) continue;
                        const float nv = srow[c * 3 + ch];
                        const float ov = brow[c * 3 + ch];
                        drow[band_c * 3 + ch] = nv;
                        const double d = double(nv) - double(ov);
                        loc_st.rms_update += d * d;
                        loc_st.total_samples += 1u;
                        if (std::fabs(float(d)) > kOneDn) ++loc_st.changed_over_1dn;
                    }
                }
            }
        }
        worker_stats[size_t(wid)] = loc_st;
    };

    if (eff_nt <= 1) {
        run_worker(0);
    } else {
        std::vector<hqp::Thread> pool;
        pool.reserve(size_t(eff_nt - 1));
        for (int t = 1; t < eff_nt; ++t) pool.emplace_back(run_worker, t);
        run_worker(0);
        for (auto& th : pool) th.join();
    }

    double sq_tot = 0.0;
    for (const auto& ws : worker_stats) {
        out_st.tiles += ws.tiles;
        out_st.proposals += ws.proposals;
        out_st.step1_fits += ws.step1_fits;
        out_st.ridge_fits += ws.ridge_fits;
        out_st.colour_fits += ws.colour_fits;
        out_st.changed_over_1dn += ws.changed_over_1dn;
        out_st.total_samples += ws.total_samples;
        sq_tot += ws.rms_update;
    }
    out_st.rms_update = std::sqrt(sq_tot / double(std::max<size_t>(1u, out_st.total_samples)));
    out_st.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out_st;
}

} // namespace heraw_photo_flux
