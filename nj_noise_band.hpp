#pragma once
#include <limits>
#include "nj_native_colour.hpp"

namespace nj_noise {
// Preserve chromatic structure independently observed in both halves. Estimate the unsupported
// broad-band component in camera opponents; the update preserves linear luminance at each site.
inline void domain(float* dst,int H,int W,const uint8_t (&cfa)[6][6],const std::vector<std::vector<float>>& raw,
                   int y0,int x0,int y1,int x1,int top,int left,int bottom,int right,double strength){
    using namespace nj_col;
    if(!dst || top<0 || left<0 || bottom>H || right>W || raw.size()<4)return;
    int h=bottom-top,w=right-left;size_t n=size_t(h)*w;
    std::vector<uint8_t> ch(n);P dR(n),dB(n),amp(n),base(n);
    std::array<P,2> halves{P(n),P(n)};double sum=0,sqe=0;
    const int nf=std::min<int>(12,raw.size());int count[2]{};
    for(int iy=0;iy<h;iy++)for(int ix=0;ix<w;ix++){
        size_t p=size_t(iy)*w+ix,i=size_t(iy+top)*W+left+ix;
        ch[p]=cfa[(iy+top)%6][(left+ix)%6];double g=dst[3*i+1];
        dR[p]=float(dst[3*i]-g);dB[p]=float(dst[3*i+2]-g);base[p]=float(g);sum+=std::abs(g);
        for(int f=0;f<nf;f++){
            int sel=int(std::lround(double(f)*(raw.size()-1)/(nf-1)));
            halves[f&1][p]+=raw[sel][i];
        }
    }
    for(int f=0;f<nf;f++)++count[f&1];
    for(size_t i=0;i<n;i++){
        halves[0][i]/=count[0];halves[1][i]/=count[1];
        double v=halves[0][i]-halves[1][i];amp[i]=float(v*v);sqe+=v*v;
    }
    const double avg=std::max(1e-7,sum/n);
    if(sqe/n<1e-8*avg*avg)return;
    const RGB norm=coverage(ch,h,w,2.5);std::array<std::array<P,2>,2> hp,scene;
    for(int k=0;k<2;k++){
        RGB z=planes(halves[k],ch,norm,h,w,2.5);
        for(int c=0;c<2;c++){
            P a(n);for(size_t i=0;i<n;i++)a[i]=z[2*c][i]-z[1][i];
            P sm=smooth(a,h,w,12);
            scene[k][c]=smooth(a,h,w,5.);
            for(size_t i=0;i<n;i++)a[i]-=sm[i];
            hp[k][c]=std::move(a);
        }
    }
    P cov(n),pow(n),signal(n);
    const P l=smooth(base,h,w,2.5),lwide=smooth(l,h,w,12);
    for(size_t i=0;i<n;i++){
        double cross=0,e=0;for(int c=0;c<2;c++){double a=hp[0][c][i],b=hp[1][c][i];cross+=a*b;e+=a*a+b*b;}
        cov[i]=float(cross);pow[i]=float(e);double d=l[i]-lwide[i];signal[i]=float(d*d);
    }
    cov=smooth(cov,h,w,6);pow=smooth(pow,h,w,6);signal=smooth(signal,h,w,5);amp=smooth(amp,h,w,5);
    P rr=smooth(dR,h,w,15),bb=smooth(dB,h,w,15);
    const P near_r=smooth(dR,h,w,1.4),near_b=smooth(dB,h,w,1.4);
    for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){
        size_t p=size_t(y-top)*w+x-left,i=size_t(y)*W+x;
        const double floor=1e-14*avg*avg;
        // Split noise estimate is measured on input, so all thresholds scale with exposure.
        double corr=2*cov[p]/(pow[p]+floor);
        double flat=ramp((.50-signal[p]/(amp[p]+floor))/.30);
        double low_snr=ramp((std::sqrt(amp[p])/(std::abs(l[p])+.04*avg+1e-9)-.025)/.05);
        // A weak opponent boundary changes the means on the same side, in the
        // same chromatic direction, in each disjoint exposure group. Exclude its
        // influence radius before any long convolution is applied.
        double edge=0;
        for(int j=-1;j<=1;j++)for(int k=-1;k<=1;k++)if(j||k){
            // Compare across the radius of the full broad convolution. Locations beyond
            // either side can still shift a platform mean without a sharp central gradient.
            size_t s=size_t(mirror(y-top+36*j,h))*w+mirror(x-left+36*k,w);double dot=0;
            for(int c=0;c<2;c++){
                const double a=scene[0][c][p]-scene[0][c][s],b=scene[1][c][p]-scene[1][c][s];
                dot+=a*b-.5*(a-b)*(a-b);
            }
            edge=std::max(edge,dot);
        }
        const double threshold=.040*std::max(.10*avg,std::abs(double(l[p])))+.15*std::sqrt(amp[p])+1e-12;
        double protect=ramp((std::sqrt(edge)/threshold-1.)/.75);
        double alpha=.90*ramp(strength/.70)*ramp((.67-corr)/.50)*flat*low_snr*(1-protect);
        // Shrink only the opponent band measured above. Native weave/edge harmonics
        // above this band are not represented by the split-half estimate.
        double dr=alpha*(rr[p]-near_r[p]),db=alpha*(bb[p]-near_b[p]),dg=-.25*(dr+db);
        dst[3*i]+=float(dg+dr);dst[3*i+1]+=float(dg);dst[3*i+2]+=float(dg+db);
    }
}
// Read immutable base halos by scanning a band at a time.
inline void refine(float* rgb,int H,int W,const uint8_t (&cfa)[6][6],const std::vector<std::vector<float>>& raw,
                   int oy,int ox,double strength,int core_y0=0,int core_x0=0,int core_y1=-1,int core_x1=-1,int n_threads=1){
    if(!rgb||raw.size()<4||H<12||W<12)return;
    for(const auto& f:raw)if(f.size()!=size_t(H)*W)return;
    const int cy0=std::max(0,core_y0),cx0=std::max(0,core_x0);
    const int cy1=(core_y1<0)?H:std::min(H,core_y1),cx1=(core_x1<0)?W:std::min(W,core_x1);
    if(cy0>=cy1||cx0>=cx1)return;
    const int block=256,halo=64;
    std::vector<std::pair<int,int>> ys,xs;
    for(int y0=0;y0<H;){
        int y1=std::min(H,y0+block-((y0+oy)%block));
        if(y1>cy0&&y0<cy1)ys.emplace_back(y0,y1);
        y0=y1;
    }
    for(int x0=0;x0<W;){
        int x1=std::min(W,x0+block-((x0+ox)%block));
        if(x1>cx0&&x0<cx1)xs.emplace_back(x0,x1);
        x0=x1;
    }
    if(ys.empty()||xs.empty())return;
    const int snap_y0=std::max(0,ys.front().first-halo),snap_y1=std::min(H,ys.back().second+halo);
    const int snap_x0=std::max(0,xs.front().first-halo),snap_x1=std::min(W,xs.back().second+halo);
    const int snap_h=snap_y1-snap_y0,snap_w=snap_x1-snap_x0;
    std::vector<float> snap(size_t(snap_h)*snap_w*3);
    for(int r=0;r<snap_h;++r)
        std::copy_n(rgb+(size_t(snap_y0+r)*W+snap_x0)*3,size_t(snap_w)*3,snap.data()+size_t(r)*snap_w*3);
    struct TileSpec{int y0,y1,x0,x1;};
    std::vector<TileSpec> tiles;tiles.reserve(ys.size()*xs.size());
    for(const auto& yp:ys)for(const auto& xp:xs)tiles.push_back({yp.first,yp.second,xp.first,xp.second});
    const int nf=std::min<int>(12,raw.size());
    std::atomic<size_t> next_tile{0};
    auto worker=[&](){
        std::vector<float> tmp;
        std::vector<std::vector<float>> fs(nf);
        while(true){
            const size_t ti=next_tile.fetch_add(1,std::memory_order_relaxed);
            if(ti>=tiles.size())break;
            const auto& tl=tiles[ti];
            const int y0=tl.y0,y1=tl.y1,x0=tl.x0,x1=tl.x1;
            const int sy=std::max(0,y0-halo),ey=std::min(H,y1+halo);
            const int sx=std::max(0,x0-halo),ex=std::min(W,x1+halo);
            const int h=ey-sy,w=ex-sx;const size_t n=size_t(h)*w;
            double absum=0,dsum=0;int nsites=0;
            for(int y=sy+1;y<ey;y+=7)for(int x=sx+1;x<ex;x+=7){
                size_t i=size_t(y)*W+x;double v=raw.front()[i];absum+=std::abs(v);double dd=v-raw.back()[i];dsum+=dd*dd;++nsites;
            }
            if(nsites>4 && std::sqrt(dsum/nsites)>.024*absum/nsites){
                tmp.resize(3*n);uint8_t cf[6][6];for(int y=0;y<6;y++)for(int x=0;x<6;x++)cf[y][x]=cfa[(y+sy)%6][(x+sx)%6];
                for(int k=0;k<nf;k++){
                    const int f=int(std::lround(double(k)*(raw.size()-1)/(nf-1)));
                    fs[k].resize(n);
                    for(int y=0;y<h;y++)std::copy_n(raw[f].data()+size_t(y+sy)*W+sx,w,fs[k].data()+size_t(y)*w);
                }
                for(int y=0;y<h;y++)
                    std::copy_n(snap.data()+(size_t(y+sy-snap_y0)*snap_w+(sx-snap_x0))*3,size_t(w)*3,tmp.data()+size_t(y)*w*3);
                domain(tmp.data(),h,w,cf,fs,y0-sy,x0-sx,y1-sy,x1-sx,0,0,h,w,strength);
                const int wy0=std::max(y0,cy0),wy1=std::min(y1,cy1);
                const int wx0=std::max(x0,cx0),wx1=std::min(x1,cx1);
                for(int y=wy0;y<wy1;y++)
                    std::copy_n(tmp.data()+(size_t(y-sy)*w+wx0-sx)*3,size_t(wx1-wx0)*3,rgb+(size_t(y)*W+wx0)*3);
            }
        }
    };
    const int eff_nt=std::min<int>(std::max(1,n_threads),int(tiles.size()));
    if(eff_nt<=1){worker();}
    else{
        std::vector<std::thread> pool;pool.reserve(eff_nt-1);
        for(int t=1;t<eff_nt;++t)pool.emplace_back(worker);
        worker();
        for(auto& th:pool)th.join();
    }
}

namespace detail_flow {
using P = std::vector<float>;
using F = std::vector<P>;
using Pair = std::array<P, 2>;

struct Estimate {
    double v = 0.0;
    double var = 0.0;
    bool valid = false;
};

struct Footprint {
    int dy = 0;
    int dx = 0;
};

using Taps = std::array<std::array<std::vector<Footprint>, 3>, 36>;

struct HalfFold {
    Pair q;
    P g, var, vg, mass;
    explicit HalfFold(size_t n) : q{P(n, 0.f), P(n, 0.f)}, g(n, 0.f), var(n, 0.f), vg(n, 0.f), mass(n, 0.f) {}
};

inline Estimate measured(
    const P& src, int H, int W, double y, double x, int colour,
    const Taps& taps, const std::vector<float>& gauss, int rad,
    double readvar, double shot, double sat
) noexcept {
    if (!std::isfinite(x + y) || x < 0.0 || y < 0.0 || x > double(W - 1) || y > double(H - 1)) return {};
    const int cy = int(std::floor(y + 0.5));
    const int cx = int(std::floor(x + 0.5));
    const int phase = (cy % 6) * 6 + (cx % 6);
    const double sy = y - double(cy);
    const double sx = x - double(cx);
    const int nk = 2 * rad + 1;
    const float* ky = gauss.data() + std::clamp(int(std::lround((sy + 0.5) * 64.0)), 0, 64) * nk + rad;
    const float* kx = gauss.data() + std::clamp(int(std::lround((sx + 0.5) * 64.0)), 0, 64) * nk + rad;
    double sw = 0.0, xx = 0.0, xy = 0.0, yy = 0.0, mx = 0.0, my = 0.0, sv = 0.0, xv = 0.0, yv = 0.0;
    for (const auto& d : taps[size_t(phase)][size_t(colour)]) {
        const int r = cy + d.dy;
        const int c = cx + d.dx;
        if (unsigned(r) >= unsigned(H) || unsigned(c) >= unsigned(W)) continue;
        const double v = src[size_t(r) * size_t(W) + size_t(c)];
        if (!std::isfinite(v) || v >= sat) continue;
        const double k = double(ky[d.dy]) * double(kx[d.dx]);
        const double u = double(d.dx) - sx;
        const double t = double(d.dy) - sy;
        sw += k;
        mx += k * u;
        my += k * t;
        sv += k * v;
        xx += k * u * u;
        xy += k * u * t;
        yy += k * t * t;
        xv += k * u * v;
        yv += k * t * v;
    }
    if (!(sw > 0.0)) return {};
    mx /= sw;
    my /= sw;
    sv /= sw;
    xx = xx / sw - mx * mx;
    xy = xy / sw - mx * my;
    yy = yy / sw - my * my;
    xv = xv / sw - mx * sv;
    yv = yv / sw - my * sv;
    const double det = xx * yy - xy * xy;
    if (!(det > double(std::numeric_limits<float>::epsilon()) * (xx + yy) * (xx + yy))) return {};
    const double gx = (yy * xv - xy * yv) / det;
    const double gy = (xx * yv - xy * xv) / det;
    const double v = sv - gx * mx - gy * my;
    const double lever = (yy * mx * mx - 2.0 * xy * mx * my + xx * my * my) / det;
    const double variance = std::max(1e-18, readvar + shot * std::max(0.0, sv)) * (1.0 + lever) / sw;
    return {v, variance, true};
}

inline P wblur(const P& src, const P& w, const P& den, int h, int w_px, double sig, nj_col::WorkerWorkspace& ws) {
    if (sig <= 1e-6) return src;
    P prod(src.size());
    for (size_t i = 0; i < src.size(); ++i) prod[i] = src[i] * w[i];
    P out = nj_col::smooth(prod, h, w_px, sig, ws);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = (den[i] > 1e-8f) ? (out[i] / den[i]) : 0.0f;
    }
    return out;
}

template <typename ParallelFn>
inline void run_rows(int rows, int nt, ParallelFn&& fn) {
    if (rows <= 0) return;
    const int eff_nt = std::max(1, std::min(nt, rows / 8));
    if (eff_nt <= 1) {
        fn(0, rows);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(size_t(eff_nt - 1));
    for (int t = 1; t < eff_nt; ++t) {
        const int r0 = (rows * t) / eff_nt;
        const int r1 = (rows * (t + 1)) / eff_nt;
        pool.emplace_back([r0, r1, &fn]() { fn(r0, r1); });
    }
    fn(0, rows / eff_nt);
    for (auto& th : pool) th.join();
}
} // namespace detail_flow

// Flow-aligned 3-scale debiased pair-conservative chroma exchange on native 1x bands.
// Uses shared 6x6 CFA local-linear MLS observations warped onto disjoint folds A and B,
// unnormalized fold exposure mass M_i, chi-square warp reliability C_i, finite-window SE
// debiasing across dyadic half-grid scales {1.5, 3.5, 7.5} half-px, and doubly-stochastic
// symmetric pair flux exchange (exact zero sum on half-grid + pointwise luma conservation).
inline void refine_flow(
    float* rgb, int H, int W, const uint8_t (&cf)[6][6],
    const std::vector<std::vector<float>>& raw,
    const std::vector<std::vector<float>>& fy,
    const std::vector<std::vector<float>>& fx,
    const std::vector<std::vector<float>>& mw,
    const std::vector<uint8_t>& duplicate,
    const float* sat,
    double rv, double shot,
    const float wb[3], const float lca[4], const std::vector<float>& ois,
    int band_y, double opt_y, double opt_x, double inv_rad,
    int core0, int core1, int nt, float strength
) {
    using namespace detail_flow;
    const int h = H / 2, w = W / 2;
    const size_t n = size_t(h) * size_t(w);
    if (!rgb || h < 4 || w < 4 || strength <= 0.0f) return;

    std::vector<int> fs;
    fs.reserve(raw.size());
    for (size_t f = 0; f < raw.size(); ++f) {
        if (f > 0 && f < duplicate.size() && duplicate[f]) continue;
        if (raw[f].size() != size_t(H) * size_t(W)) continue;
        if (f > 0 && (f >= fy.size() || f >= fx.size() || f >= mw.size() ||
                      fy[f].size() != n || fx[f].size() != n || mw[f].size() != n)) continue;
        fs.push_back(int(f));
    }
    if (fs.size() < 4) return;

    int count[3] = {};
    for (const auto& row : cf) {
        for (uint8_t c : row) {
            if (c > 2u) return;
            ++count[c];
        }
    }
    const int min_cnt = std::min({count[0], count[1], count[2]});
    if (min_cnt < 1) return;

    const double sig = 6.0 / std::sqrt(double(min_cnt));
    const double sig0_h = 0.5 * sig;
    const double sig0_h2 = sig0_h * sig0_h;
    const int rad = int(std::ceil(3.0 * sig));
    const int nk = 2 * rad + 1;
    std::vector<float> gauss(size_t(65 * nk));
    for (int f = 0; f <= 64; ++f) {
        for (int a = -rad; a <= rad; ++a) {
            const double dx = double(a) - (double(f) / 64.0 - 0.5);
            gauss[size_t(f * nk + rad + a)] = float(std::exp(-0.5 * dx * dx / (sig * sig)));
        }
    }

    Taps taps;
    const int by6 = ((band_y % 6) + 6) % 6;
    for (int y = 0; y < 6; ++y) {
        for (int x = 0; x < 6; ++x) {
            for (int dy = -rad; dy <= rad; ++dy) {
                for (int dx = -rad; dx <= rad; ++dx) {
                    const int yy = ((y + dy + by6) % 6 + 6) % 6;
                    const int xx = ((x + dx) % 6 + 6) % 6;
                    taps[size_t(y * 6 + x)][cf[yy][xx]].push_back({dy, dx});
                }
            }
        }
    }

    const double wb_s[3] = {
        std::max(1e-6, double(wb ? wb[0] : 1.0f)),
        std::max(1e-6, double(wb ? wb[1] : 1.0f)),
        std::max(1e-6, double(wb ? wb[2] : 1.0f))
    };
    const double lca_s[4] = {
        lca ? double(lca[0]) : 0.0, lca ? double(lca[1]) : 0.0,
        lca ? double(lca[2]) : 0.0, lca ? double(lca[3]) : 0.0
    };

    HalfFold A(n), B(n);
    Pair base{P(n, 0.f), P(n, 0.f)};
    P base_g(n, 0.f);
    run_rows(h, nt, [&](int y0, int y1) {
        for (int r = y0; r < y1; ++r) {
            for (int c = 0; c < w; ++c) {
                const size_t i = size_t(r) * size_t(w) + size_t(c);
                const double y = 2.0 * double(r) + 0.5;
                const double x = 2.0 * double(c) + 0.5;
                const double oy = y - opt_y;
                const double ox = x - opt_x;
                const double r2 = (oy * oy + ox * ox) * inv_rad * inv_rad;
                double v0[3] = {};
                for (int j = 0; j < 2; ++j) {
                    for (int k = 0; k < 2; ++k) {
                        const float* p = rgb + 3u * (size_t(2 * r + j) * size_t(W) + size_t(2 * c + k));
                        for (int ch = 0; ch < 3; ++ch) v0[ch] += 0.25 * wb_s[ch] * double(p[ch]);
                    }
                }
                base[0][i] = float(v0[0] - v0[1]);
                base[1][i] = float(v0[2] - v0[1]);
                base_g[i] = float(v0[1]);

                double sw[2] = {}, s[2][3] = {}, sv[2] = {}, sg[2] = {}, mass[2] = {};
                for (size_t k = 0; k < fs.size(); ++k) {
                    const int f = fs[k];
                    const int g = int(((k + 1u) >> 1u) & 1u);
                    const double supp = (f == 0) ? 1.0 : std::clamp(double(mw[size_t(f)][i]), 0.0, 1.0);
                    if (!(supp > 0.0)) continue;
                    const double dy = (f == 0) ? 0.0 : 2.0 * double(fy[size_t(f)][i]);
                    const double dx = (f == 0) ? 0.0 : 2.0 * double(fx[size_t(f)][i]);
                    if (!std::isfinite(dy + dx)) continue;

                    double ev[3] = {}, v[3] = {};
                    bool good = true;
                    const double sat_f = sat ? double(sat[f]) : 1.0;
                    for (int ch = 0; ch < 3; ++ch) {
                        double sy = y + dy;
                        double sx = x + dx;
                        if (ch != 1) {
                            const int b = (ch == 2) ? 1 : 0;
                            const double k_lca = lca_s[2 * b] + lca_s[2 * b + 1] * r2;
                            sy += k_lca * oy;
                            sx += k_lca * ox;
                            if (ois.size() >= size_t(f + 1) * 4u) {
                                sy += double(ois[size_t(f) * 4u + size_t(b * 2)]);
                                sx += double(ois[size_t(f) * 4u + size_t(b * 2 + 1)]);
                            }
                        }
                        const auto z = measured(raw[size_t(f)], H, W, sy, sx, ch, taps, gauss, rad, rv, shot, sat_f);
                        if (!z.valid) {
                            good = false;
                            break;
                        }
                        v[ch] = wb_s[ch] * z.v;
                        ev[ch] = wb_s[ch] * wb_s[ch] * z.var;
                    }
                    if (!good) continue;
                    const double tr = ev[0] + 2.0 * ev[1] + ev[2];
                    const double wt = supp / std::max(1e-18, tr);
                    s[g][0] += wt * (v[0] - v[1]);
                    s[g][1] += wt * (v[2] - v[1]);
                    s[g][2] += wt * v[1];
                    sw[g] += wt;
                    sv[g] += wt * wt * tr;
                    sg[g] += wt * wt * ev[1];
                    mass[g] += supp;
                }
                if (sw[0] > 0.0 && sw[1] > 0.0) {
                    for (int g = 0; g < 2; ++g) {
                        auto& Fg = g ? B : A;
                        Fg.q[0][i] = float(s[g][0] / sw[g]);
                        Fg.q[1][i] = float(s[g][1] / sw[g]);
                        Fg.g[i] = float(s[g][2] / sw[g]);
                        Fg.var[i] = float(sv[g] / (sw[g] * sw[g]));
                        Fg.vg[i] = float(sg[g] / (sw[g] * sw[g]));
                        Fg.mass[i] = float(mass[g]);
                    }
                }
            }
        }
    });

    nj_col::WorkerWorkspace ws;
    P g_supp(n, 0.f), w_s(n, 0.f);
    bool any_supp = false;
    for (size_t i = 0; i < n; ++i) {
        const double m_i = std::min(double(A.mass[i]), double(B.mass[i]));
        w_s[i] = float(std::clamp(m_i, 0.0, 1.0));
        const float gs = float(nj_col::ramp((m_i - 0.15) / 0.85));
        g_supp[i] = gs;
        if (gs > 0.0f) any_supp = true;
    }
    if (!any_supp) return;

    Pair u{P(n, 0.f), P(n, 0.f)};
    if (any_supp) {
        {
            double gsum = 0.0;
            size_t gcnt = 0;
            for (size_t i = 0; i < n; i += 4) {
                if (base_g[i] > 0.0f) {
                    gsum += double(base_g[i]);
                    ++gcnt;
                }
            }
            const float glo = float(std::max(1e-4, 0.30 * (gcnt ? (gsum / double(gcnt)) : 0.01)));
            std::vector<float> rr, rb;
            rr.reserve(n / 16 + 1);
            rb.reserve(n / 16 + 1);
            for (size_t i = 0; i < n; i += 16) {
                if (w_s[i] > 0.2f && base_g[i] >= glo && base_g[i] <= 0.75f) {
                    rr.push_back(base[0][i] / base_g[i]);
                    rb.push_back(base[1][i] / base_g[i]);
                }
            }
            if (rr.size() >= 32) {
                std::nth_element(rr.begin(), rr.begin() + rr.size() / 2, rr.end());
                std::nth_element(rb.begin(), rb.begin() + rb.size() / 2, rb.end());
                const float kr = std::clamp(rr[rr.size() / 2], -0.35f, 0.35f);
                const float kb = std::clamp(rb[rb.size() / 2], -0.35f, 0.35f);
                for (size_t i = 0; i < n; ++i) {
                    base[0][i] -= kr * base_g[i];
                    base[1][i] -= kb * base_g[i];
                    A.q[0][i] -= kr * A.g[i];
                    A.q[1][i] -= kb * A.g[i];
                    B.q[0][i] -= kr * B.g[i];
                    B.q[1][i] -= kb * B.g[i];
                }
            }
        }

        constexpr std::array<double, 5> kPreSig = {0.0, 1.5, 3.5, 7.5, 16.0};
        std::array<Pair, 5> LA, LB;
        LA[0] = A.q;
        LB[0] = B.q;
        for (size_t lv = 1; lv < 5; ++lv) {
            const P den_lv = nj_col::smooth(w_s, h, w, kPreSig[lv], ws);
            for (int c = 0; c < 2; ++c) {
                LA[lv][size_t(c)] = wblur(A.q[size_t(c)], w_s, den_lv, h, w, kPreSig[lv], ws);
                LB[lv][size_t(c)] = wblur(B.q[size_t(c)], w_s, den_lv, h, w, kPreSig[lv], ws);
            }
        }

        // Chi-square warp reliability C_i over high-passed [sig, 15px] opponent + green split residuals.
        const double local_sig = 0.5 * std::sqrt(sig * 15.0);
        P e_d_opp(n, 0.f), e_v_opp(n, 0.f), e_chi_g(n, 0.f);
        for (size_t i = 0; i < n; ++i) {
            const double wi = w_s[i];
            if (!(wi > 0.0)) continue;
            double diff_o = 0.0;
            for (int c = 0; c < 2; ++c) {
                const double ha = double(LA[0][size_t(c)][i]) - double(LA[3][size_t(c)][i]);
                const double hb = double(LB[0][size_t(c)][i]) - double(LB[3][size_t(c)][i]);
                diff_o += (ha - hb) * (ha - hb);
            }
            const double dg = double(A.g[i]) - double(B.g[i]);
            e_d_opp[i] = float(0.25 * wi * diff_o);
            e_v_opp[i] = float(0.25 * wi * (double(A.var[i]) + double(B.var[i])));
            e_chi_g[i] = float(wi * dg * dg / std::max(1e-18, double(A.vg[i]) + double(B.vg[i])));
        }
        const P sloc = nj_col::smooth(w_s, h, w, local_sig, ws);
        e_d_opp = nj_col::smooth(e_d_opp, h, w, local_sig, ws);
        e_v_opp = nj_col::smooth(e_v_opp, h, w, local_sig, ws);
        e_chi_g = nj_col::smooth(e_chi_g, h, w, local_sig, ws);

        P cred(n, 0.f);
        for (size_t i = 0; i < n; ++i) {
            if (e_d_opp[i] > 0.0f && e_v_opp[i] > 0.0f && sloc[i] > 1e-6f) {
                const double r_opp = std::min(1.0, double(e_v_opp[i]) / std::max(1e-18, double(e_d_opp[i])));
                const double r_grn = std::min(1.0, double(sloc[i]) / std::max(1e-18, double(e_chi_g[i])));
                cred[i] = float(r_opp * r_grn);
            }
        }

        const double gamma_max = 0.92 * nj_col::ramp(double(strength) / 0.70);
        const double near_h = 0.50;
        const P fine0 = nj_col::smooth(base[0], h, w, near_h, ws);
        const P fine1 = nj_col::smooth(base[1], h, w, near_h, ws);
        std::vector<double> cur0(n), cur1(n), nxt0(n), nxt1(n);
        for (size_t i = 0; i < n; ++i) {
            cur0[i] = double(fine0[i]);
            cur1[i] = double(fine1[i]);
        }

        constexpr std::array<double, 4> kRadii = {1.5, 3.5, 7.5, 16.0};
        constexpr std::array<int, 4> kStrides = {1, 2, 4, 8};

        struct EdgeTap {
            int dy = 0;
            int dx = 0;
            double w = 0.0;
            double v_scale = 0.0;
        };

        P p_raw(n), d_raw(n), k_raw(n), gamma_l(n, 0.f), gamma_lv0(n, 0.f);
        for (int lv = 0; lv < 4; ++lv) {
            const double r_lv = kRadii[size_t(lv)];
            const double pre_lv = kPreSig[size_t(lv)];
            const double tau_a2 = sig0_h2 + pre_lv * pre_lv;
            const double tau_b2 = sig0_h2 + r_lv * r_lv;
            const double kappa_band = sig0_h2 * ((tau_b2 - tau_a2) * (tau_b2 - tau_a2)) /
                                      (tau_a2 * tau_b2 * (tau_a2 + tau_b2));
            for (size_t i = 0; i < n; ++i) {
                const double da0 = double(LA[size_t(lv)][0][i]) - double(LA[size_t(lv + 1)][0][i]);
                const double da1 = double(LA[size_t(lv)][1][i]) - double(LA[size_t(lv + 1)][1][i]);
                const double db0 = double(LB[size_t(lv)][0][i]) - double(LB[size_t(lv + 1)][0][i]);
                const double db1 = double(LB[size_t(lv)][1][i]) - double(LB[size_t(lv + 1)][1][i]);
                p_raw[i] = float(da0 * db0 + da1 * db1);
                d_raw[i] = float(0.25 * ((da0 - db0) * (da0 - db0) + (da1 - db1) * (da1 - db1)));
                k_raw[i] = float(0.25 * kappa_band * (double(A.var[i]) + double(B.var[i])));
            }
            const double win_sig_s = r_lv;
            const double win_sig_n = 2.0 * r_lv;
            const P den_s = nj_col::smooth(w_s, h, w, win_sig_s, ws);
            const P den_n = nj_col::smooth(w_s, h, w, win_sig_n, ws);
            const P P_m = wblur(p_raw, w_s, den_s, h, w, win_sig_s, ws);
            const P D_m = wblur(d_raw, w_s, den_n, h, w, win_sig_n, ws);
            const P K_m = wblur(k_raw, w_s, den_n, h, w, win_sig_n, ws);

            const double n_ind_base = 1.0 + (2.0 * win_sig_s * win_sig_s) / tau_a2;
            const double n_ind_cap = std::max(1.0, double(h) * double(w) / (6.283185307179586 * tau_a2));
            bool any_gamma = false;
            for (size_t i = 0; i < n; ++i) {
                const double gs = double(g_supp[i]);
                const double ci = double(cred[i]);
                if (!(gs > 0.0 && ci > 0.0)) {
                    gamma_l[i] = 0.0f;
                    continue;
                }
                const double n_ind = std::max(1.0, std::min(n_ind_cap, n_ind_base * std::clamp(double(den_s[i]), 0.1, 1.0)));
                const double n_null = std::max(double(D_m[i]), double(K_m[i]));
                const double se_h0 = std::sqrt(2.0 / n_ind) * n_null;
                const double s_net = std::max(0.0, double(P_m[i]) - 1.25 * se_h0);
                const double n_eff = std::min(double(D_m[i]), 1.25 * double(K_m[i]));
                const double snr_taper = nj_col::ramp((4.0 - s_net / std::max(1e-18, n_eff)) / 3.2);
                const float g_val = float(gamma_max * gs * ci * snr_taper * (n_eff / (s_net + n_eff + 1e-18)));
                gamma_l[i] = g_val;
                if (g_val > 0.0f) any_gamma = true;
            }
            if (lv == 0) gamma_lv0 = gamma_l;
            if (!any_gamma) continue;

            const int stride = kStrides[size_t(lv)];
            std::vector<EdgeTap> edges;
            edges.reserve(44);
            double w_sum = 0.0;
            for (int py = -3; py <= 3; ++py) {
                for (int px = -3; px <= 3; ++px) {
                    const int d2_lat = py * py + px * px;
                    if (d2_lat < 1 || d2_lat > 13) continue;
                    const int dy = stride * py;
                    const int dx = stride * px;
                    const double d2 = double(dy * dy + dx * dx);
                    const double wt = std::exp(-0.5 * d2 / (r_lv * r_lv));
                    const double v_sc = (sig0_h2 / tau_a2) * (1.0 - std::exp(-d2 / (4.0 * tau_a2)));
                    edges.push_back({dy, dx, wt, v_sc});
                    w_sum += wt;
                }
            }
            for (auto& e : edges) e.w /= w_sum;

            const float* __restrict ta0 = LA[size_t(lv)][0].data();
            const float* __restrict ta1 = LA[size_t(lv)][1].data();
            const float* __restrict tb0 = LB[size_t(lv)][0].data();
            const float* __restrict tb1 = LB[size_t(lv)][1].data();
            const float* __restrict ga = A.g.data();
            const float* __restrict gb = B.g.data();
            const float* __restrict va = A.var.data();
            const float* __restrict vb = B.var.data();
            const float* __restrict vga = A.vg.data();
            const float* __restrict vgb = B.vg.data();
            const float* __restrict gm = gamma_l.data();

            run_rows(h, nt, [&](int y0, int y1) {
                for (int y = y0; y < y1; ++y) {
                    for (int x = 0; x < w; ++x) {
                        const size_t i = size_t(y) * size_t(w) + size_t(x);
                        const double gi = double(gm[i]);
                        if (!(gi > 0.0)) {
                            nxt0[i] = cur0[i];
                            nxt1[i] = cur1[i];
                            continue;
                        }
                        double dr = 0.0, db = 0.0;
                        const double c0i = cur0[i], c1i = cur1[i];
                        for (const auto& e : edges) {
                            const int yy = y + e.dy;
                            const int xx = x + e.dx;
                            if (unsigned(yy) >= unsigned(h) || unsigned(xx) >= unsigned(w)) continue;
                            const size_t j = size_t(yy) * size_t(w) + size_t(xx);
                            const double gj = double(gm[j]);
                            if (!(gj > 0.0)) continue;
                            const double v_ij = e.v_scale * (double(va[i]) + double(va[j]) + double(vb[i]) + double(vb[j]));
                            if (!(v_ij > 0.0)) continue;
                            const double c_ij = double(ta0[i] - ta0[j]) * double(tb0[i] - tb0[j]) +
                                                double(ta1[i] - ta1[j]) * double(tb1[i] - tb1[j]);
                            const double vg_ij = e.v_scale * (double(vga[i]) + double(vga[j]) + double(vgb[i]) + double(vgb[j]));
                            const double g_ij = double(ga[i] - ga[j]) * double(gb[i] - gb[j]);
                            const double step_e = std::max(0.0, c_ij - 0.80 * v_ij) +
                                                  0.50 * std::max(0.0, g_ij - 2.5 * vg_ij);
                            const double s_ij = v_ij / (v_ij + step_e);
                            const double mob = (2.0 * gi * gj) / (gi + gj);
                            const double k_ij = e.w * mob * s_ij;
                            dr += k_ij * (cur0[j] - c0i);
                            db += k_ij * (cur1[j] - c1i);
                        }
                        nxt0[i] = c0i + dr;
                        nxt1[i] = c1i + db;
                    }
                }
            });
            cur0.swap(nxt0);
            cur1.swap(nxt1);
        }

        for (size_t i = 0; i < n; ++i) {
            const double df0 = 0.85 * double(gamma_lv0[i]) * (double(base[0][i]) - double(fine0[i]));
            const double df1 = 0.85 * double(gamma_lv0[i]) * (double(base[1][i]) - double(fine1[i]));
            u[0][i] = float(cur0[i] - double(fine0[i]) - df0);
            u[1][i] = float(cur1[i] - double(fine1[i]) - df1);
        }
    }

    const int cy0 = std::clamp(core0, 0, H);
    const int cy1 = std::clamp(core1, cy0, H);
    const double dg_den = 2.0 + wb_s[1] / wb_s[0] + wb_s[1] / wb_s[2];
    run_rows(cy1 - cy0, nt, [&](int dy0, int dy1) {
        for (int y = cy0 + dy0; y < cy0 + dy1; ++y) {
            const double hy = (double(y) - 0.5) * 0.5;
            for (int x = 0; x < W; ++x) {
                const double hx = (double(x) - 0.5) * 0.5;
                const double dr = nj_col::bil(u[0], h, w, hx, hy);
                const double db = nj_col::bil(u[1], h, w, hx, hy);
                if (dr == 0.0 && db == 0.0) continue;
                const double dg = -(dr / wb_s[0] + db / wb_s[2]) / dg_den;
                const double dd0 = (dr + wb_s[1] * dg) / wb_s[0];
                const double dd2 = (db + wb_s[1] * dg) / wb_s[2];
                float* px = rgb + 3u * (size_t(y) * size_t(W) + size_t(x));
                const float r0 = px[0], g0 = px[1], b0 = px[2];
                const float r1 = r0 + float(dd0);
                const float b1 = b0 + float(dd2);
                const float g1 = float(double(g0) - 0.5 * ((double(r1) - double(r0)) + (double(b1) - double(b0))));
                px[0] = r1;
                px[1] = g1;
                px[2] = b1;
            }
        }
    });
}
} // namespace nj_noise
