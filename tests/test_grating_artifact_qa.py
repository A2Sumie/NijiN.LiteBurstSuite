#!/usr/bin/env python3
"""
NijiN.LiteBurstSuite Automated Periodic Grating Artifact QA Oracle (test_grating_artifact_qa.py).

Detects periodic grating / grid / zipper / checkerboard / block-fence / banding
artifacts (`栅状 artefact`) via four orthogonal, first-principles detectors:
  - D1: 2D FFT lattice-harmonic narrowband spike detector (N=192 exact-bin grid)
        across luma (Y) and opponent chroma (R-G, B-G) for Bayer 2x2, X-Trans 6x6/3x3,
        and 1.5x (3:2) polyphase harmonics, with on-axis ridge immunity.
  - D2: Phase-folded subpixel/CFA residual contrast (mod 2, mod 3, mod 6) inside
        blur-P-masked smooth/bokeh/ramp regions with quadrant phase consistency.
  - D3: Periodic block / tile / stripe boundary grating (P in {16,32,64,128,192,256,384})
        measuring signed step, unsigned jump, and 1px fence crease ratios & amplitudes.
  - D4: 1D narrowband row/column banding (ADC/C13 grating) via detrended 1D FFT
        with split-half cross-spectral phase coherence.

Usage:
  python3 tests/test_grating_artifact_qa.py --self-test [--weave-exr PATH]
  python3 tests/test_grating_artifact_qa.py <img1> [img2 ...] [--scale 1|1.5|2] [--cfa bayer|xtrans|auto] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter


# ---------------------------------------------------------------------------
# Image I/O & Opponent Color Decomposition
# ---------------------------------------------------------------------------

def _apply_srgb_oetf(arr: np.ndarray) -> np.ndarray:
    """Convert linear [0, ...] RGB to perceptual sRGB [0, 1] float32."""
    arr = np.clip(arr, 0.0, None)
    p99 = float(np.percentile(arr, 99.5))
    if p99 > 1.05:
        arr = arr / max(p99, 1e-6)
    arr = np.clip(arr, 0.0, 1.0)
    arr = np.where(
        arr <= 0.0031308,
        12.92 * arr,
        1.055 * np.power(np.maximum(arr, 1e-12), 1.0 / 2.4) - 0.055,
    )
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def load_rgb_float(path: str | Path, linear: bool = False) -> np.ndarray:
    """Load TIFF/PNG/JPG/EXR/WEBP as perceptual float32 RGB in [0, 1]."""
    p = Path(path)
    ext = p.suffix.lower()
    arr = None
    if ext in (".tif", ".tiff"):
        import tifffile
        arr = tifffile.imread(str(p))
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] > 3:
            arr = arr[:, :, :3]
        if arr.dtype == np.uint16:
            arr = arr.astype(np.float32) / 65535.0
        elif arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        else:
            arr = arr.astype(np.float32)
    elif ext == ".exr":
        import cv2
        bgr = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if bgr is None:
            raise RuntimeError(f"Failed to read EXR: {p}")
        if bgr.ndim == 2:
            arr = np.stack([bgr, bgr, bgr], axis=-1).astype(np.float32)
        else:
            arr = cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32)
    else:
        import cv2
        bgr = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {p}")
        if bgr.ndim == 2:
            rgb = np.stack([bgr, bgr, bgr], axis=-1)
        else:
            rgb = cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2RGB)
        if rgb.dtype == np.uint16:
            arr = rgb.astype(np.float32) / 65535.0
        elif rgb.dtype == np.uint8:
            arr = rgb.astype(np.float32) / 255.0
        else:
            arr = rgb.astype(np.float32)

    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    if ext == ".exr" or linear:
        # Convert linear scene light into perceptual sRGB [0, 1] so shadow gratings and
        # amplitude thresholds reflect true visual perceptibility consistently across formats.
        arr = _apply_srgb_oetf(arr)
    return arr


def to_opponent(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Return luma Y and opponent chroma RG = R-G, BG = B-G (float32)."""
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]
    y = (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)
    rg = (r - g).astype(np.float32)
    bg = (b - g).astype(np.float32)
    return {"Y": y, "RG": rg, "BG": bg}


def _smooth_mask(y: np.ndarray, blur_k: int = 6, grad_thresh: float = 0.018) -> np.ndarray:
    """
    Smooth/bokeh/ramp pixel mask computed on blur_k-averaged luma so that a period-blur_k
    grating averages out and CANNOT mask itself out, while real scene edges & textures are excluded.
    """
    yb = uniform_filter(y.astype(np.float32), size=blur_k, mode="reflect")
    gx = np.abs(np.diff(yb, axis=1, prepend=yb[:, :1]))
    gy = np.abs(np.diff(yb, axis=0, prepend=yb[:1, :]))
    gmag = gx + gy
    # Smooth local gradient field so edges have a safety margin
    g_local = uniform_filter(gmag, size=max(5, blur_k), mode="reflect")
    non_clip = (y > 0.005) & (y < 0.985)
    return non_clip & (g_local < grad_thresh)


# ---------------------------------------------------------------------------
# D1: 2D FFT Lattice-Harmonic Spike Detector
# ---------------------------------------------------------------------------

def _lattice_bins(N: int, scale: float, cfa: str) -> list[tuple[int, int, str]]:
    """
    Exact integer FFT bin coordinates (ky, kx, label) for hardware/algorithmic lattices.
    N is divisible by 12 (prefer 192 = 64*3, fallback 96 or 48) so 1/2, 1/3, 1/4, 1/6 are exact bins.
    """
    bins: dict[tuple[int, int], str] = {}

    def add(fy_num: int, fy_den: int, fx_num: int, fx_den: int, label: str):
        if (N * fy_num) % fy_den != 0 or (N * fx_num) % fx_den != 0:
            return
        ky = (N * fy_num) // fy_den
        kx = (N * fx_num) // fx_den
        if ky == 0 and kx == 0:
            return
        # Canonicalize into upper-half / rfft2 domain: ky in [0, N//2], kx in [0, N//2]
        # (also keep negative ky = N - ky for diagonal harmonics like (1/6, -1/6)!)
        key = (ky % N, kx % N)
        if key not in bins:
            bins[key] = label

    # Bayer 2x2 zipper / maze (output Nyquist)
    add(1, 2, 0, 1, "bayer_2px_v")
    add(0, 1, 1, 2, "bayer_2px_h")
    add(1, 2, 1, 2, "bayer_2px_diag")

    # 2x scaled Bayer sensor Nyquist (0.5 cyc/1x-px = 0.25 cyc/2x-px)
    if abs(scale - 2.0) < 0.1 or scale == 0.0:
        add(1, 4, 0, 1, "bayer2x_4px_v")
        add(0, 1, 1, 4, "bayer2x_4px_h")
        add(1, 4, 1, 4, "bayer2x_4px_diag")
        add(3, 4, 1, 4, "bayer2x_4px_diag2")

    # 1.5x (3:2) polyphase beat (1/3 cyc/out-px)
    if abs(scale - 1.5) < 0.1 or scale == 0.0:
        add(1, 3, 0, 1, "poly15x_3px_v")
        add(0, 1, 1, 3, "poly15x_3px_h")
        add(1, 3, 1, 3, "poly15x_3px_diag")
        add(2, 3, 1, 3, "poly15x_3px_diag2")

    # X-Trans 6x6 / 3x3 lattice harmonics
    if cfa in ("xtrans", "auto"):
        for ky_n in (0, 1, 2, 3, 4, 5):
            for kx_n in (0, 1, 2, 3):
                if ky_n == 0 and kx_n == 0:
                    continue
                if kx_n == 0 and ky_n > 3:
                    continue
                add(ky_n, 6, kx_n, 6, f"xtrans_6px_{ky_n}_{kx_n}")
        # X-Trans at 1.5x output scale -> 9px fundamental & harmonics (exact bin when N % 9 == 0, e.g. 288/144)
        if abs(scale - 1.5) < 0.1 or scale == 0.0:
            for (ky_n, kx_n) in ((1, 0), (0, 1), (2, 0), (0, 2), (1, 1), (8, 1), (2, 2), (7, 2)):
                add(ky_n, 9, kx_n, 9, f"xtrans15x_9px_{ky_n}_{kx_n}")
        # X-Trans at 2x output scale -> 12px fundamental & harmonics (exact bin when N % 12 == 0)
        if abs(scale - 2.0) < 0.1 or scale == 0.0:
            for (ky_n, kx_n) in ((1, 0), (0, 1), (1, 1), (11, 1)):
                add(ky_n, 12, kx_n, 12, f"xtrans2x_12px_{ky_n}_{kx_n}")

    return [(ky, kx, lbl) for (ky, kx), lbl in bins.items()]


def run_d1_fft_lattice(
    opp: dict[str, np.ndarray],
    scale: float = 0.0,
    cfa: str = "auto",
    ratio_thresh: float = 16.0,
    amp_thresh: float = 0.0011,
) -> dict[str, Any]:
    """
    D1: Tiled Hann-windowed 2D FFT lattice-harmonic spike detector on smooth/bokeh tiles.
    N=288 (= 32 * 9) gives exact zero-leakage FFT bins for periods 2, 3, 4, 6, 8, 9, 12, 16, 18, 24, 32, 36.
    """
    y = opp["Y"]
    H, W = y.shape
    min_dim = min(H, W)
    if min_dim >= 288:
        N = 288
    elif min_dim >= 144:
        N = 144
    elif min_dim >= 72:
        N = 72
    elif min_dim >= 48:
        N = 48
    else:
        return {"detector": "D1_fft_lattice", "status": "SKIP", "reason": f"image too small ({W}x{H})", "hits": []}

    # Select candidate tiles on a grid (up to 8x8 = 64 tiles)
    ny = max(1, min(8, (H - N) // max(1, N // 2) + 1)) if H > N else 1
    nx = max(1, min(8, (W - N) // max(1, N // 2) + 1)) if W > N else 1
    ys = np.linspace(0, H - N, ny, dtype=int) if ny > 1 else [0]
    xs = np.linspace(0, W - N, nx, dtype=int) if nx > 1 else [0]

    # Classify tiles by smoothness computed on blur-6 luma (immune to period 2/3/6 gratings!)
    yb6 = uniform_filter(y, size=6, mode="reflect")
    gx = np.abs(np.diff(yb6, axis=1, prepend=yb6[:, :1]))
    gy = np.abs(np.diff(yb6, axis=0, prepend=yb6[:1, :]))
    gfield = gx + gy

    smooth_tiles: list[tuple[int, int, float]] = []
    valid_tiles: list[tuple[int, int, float]] = []
    for ty in ys:
        for tx in xs:
            patch_y = y[ty:ty + N, tx:tx + N]
            clip_frac = float(np.mean((patch_y <= 0.003) | (patch_y >= 0.99)))
            if clip_frac > 0.15:
                continue
            g75 = float(np.percentile(gfield[ty:ty + N, tx:tx + N], 75))
            valid_tiles.append((int(ty), int(tx), g75))
            if g75 < 0.022:
                smooth_tiles.append((int(ty), int(tx), g75))

    # Prefer smooth/bokeh/mid-low-gradient tiles; if none exist (e.g. tight textured crop),
    # fall back to the smoothest 25% of valid tiles with stricter ratio guard so fabric doesn't FP.
    used_smooth = len(smooth_tiles) >= 1
    if used_smooth:
        # Sort smoothest first, cap at 32 tiles for speed
        smooth_tiles.sort(key=lambda t: t[2])
        chosen = smooth_tiles[:32]
        eff_ratio_thresh = ratio_thresh
    elif valid_tiles:
        valid_tiles.sort(key=lambda t: t[2])
        chosen = valid_tiles[:max(1, min(16, len(valid_tiles) // 2))]
        # Textured-only crop: only flag extreme narrowband spikes that sit well above local texture
        eff_ratio_thresh = ratio_thresh * 3.0
    else:
        return {"detector": "D1_fft_lattice", "status": "SKIP", "reason": "all tiles clipped", "hits": []}

    win1d = np.hanning(N).astype(np.float64)
    win2d = np.outer(win1d, win1d)
    win_l2_sq = float(np.sum(win2d * win2d))  # Parseval normalization for PSD -> variance
    win_sum = float(np.sum(win2d))

    targets = _lattice_bins(N, scale, cfa)
    target_set = {(ky, kx) for ky, kx, _ in targets}

    # Precompute local annular background masks for each target bin in rfft2 grid (N x (N//2+1))
    ny_f = N
    nx_f = N // 2 + 1
    ky_grid = np.arange(ny_f)[:, None]
    kx_grid = np.arange(nx_f)[None, :]

    hits = []
    worst_ratio = 0.0
    worst_amp = 0.0
    worst_label = "none"

    for ch_name in ("Y", "RG", "BG"):
        ch = opp[ch_name]
        psd_acc = np.zeros((ny_f, nx_f), dtype=np.float64)
        for ty, tx, _ in chosen:
            patch = ch[ty:ty + N, tx:tx + N].astype(np.float64)
            patch = patch - float(np.mean(patch))
            F = np.fft.rfft2(patch * win2d)
            psd_acc += (F.real * F.real + F.imag * F.imag)
        psd = psd_acc / float(len(chosen))

        # Scale PSD into per-bin mean-square amplitude units:
        # For a sinusoid A*cos(2*pi*(fx*x + fy*y)), one conjugate peak carries (A/2)^2 * (win_sum)^2
        # (or A^2 * win_sum^2 for Nyquist bin where conjugate coincides with itself).
        # Total excess power over 3x3 Hann mainlobe / (N^2 * win_l2_sq) = variance contributed by spike!
        for ky, kx, lbl in targets:
            # 3x3 mainlobe around exact bin (handles 0.5-bin edge rounding, preserves narrowband focus)
            dy = np.minimum(np.abs(ky_grid - ky), N - np.abs(ky_grid - ky))
            dx = np.abs(kx_grid - kx)
            r2 = dy * dy + dx * dx

            peak_val = float(psd[ky, kx])
            # 2D annular background r in [4, 10], excluding DC and axis ridges unless target is on axis
            ann_mask = (r2 >= 16) & (r2 <= 100)
            # Exclude other lattice bins from background estimate
            for oky, okx in target_set:
                ody = min(abs(oky - ky), N - abs(oky - ky))
                odx = abs(okx - kx)
                if ody <= 10 and odx <= 10 and (oky != ky or okx != kx):
                    ann_mask[oky, okx] = False
            # Exclude DC region
            dc_dy = np.minimum(ky_grid, N - ky_grid)
            ann_mask &= (dc_dy * dc_dy + kx_grid * kx_grid >= 16)

            bg_2d = float(np.median(psd[ann_mask])) if np.any(ann_mask) else 1e-18

            # Critical anti-FP: for on-axis targets (ky==0 or kx==0), ALSO compare against
            # the 1D ridge along that exact axis (radius 4..10) so natural H/V scene edges never FP!
            bg_axis = 0.0
            if ky == 0:
                ax_idx = [x for x in range(max(4, kx - 10), min(nx_f, kx + 11)) if abs(x - kx) >= 4 and (0, x) not in target_set]
                if ax_idx:
                    bg_axis = float(np.median(psd[0, ax_idx]))
            elif kx == 0:
                ax_idx = [y_i for y_i in range(4, N // 2 + 1) if 4 <= abs(y_i - ky) <= 10 and (y_i, 0) not in target_set]
                if ax_idx:
                    bg_axis = float(np.median(psd[ax_idx, 0]))

            bg = max(bg_2d, bg_axis, 1e-18)
            ratio = peak_val / bg

            # Narrowband sharpness check: genuine hardware lattice spikes have sharp peak vs r=2..3 ring
            ring_mask = (r2 >= 4) & (r2 <= 9)
            ring_med = float(np.median(psd[ring_mask])) if np.any(ring_mask) else bg
            sharpness = peak_val / max(ring_med, 1e-18)

            # Recover equivalent RMS amplitude of the narrowband component via Parseval
            # Account for conjugate symmetry in rfft2: kx in (0, N/2) has a conjugate partner
            lobe_mask = (r2 <= 2)
            excess_pow = float(np.sum(np.maximum(psd[lobe_mask] - bg, 0.0)))
            sym_factor = 1.0 if (kx == 0 or kx == N // 2) and (ky == 0 or ky == N // 2) else 2.0
            # Parseval: sum(|F|^2) = N^2 * sum((x * w)^2) ~ N^2 * win_l2_sq * var(x)
            amp_rms = math.sqrt(max(0.0, sym_factor * excess_pow) / (float(N * N) * win_l2_sq))

            if ratio > worst_ratio and amp_rms >= amp_thresh * 0.5:
                worst_ratio = ratio
                worst_amp = amp_rms
                worst_label = f"{ch_name}:{lbl}"

            if ratio >= eff_ratio_thresh and amp_rms >= amp_thresh and sharpness >= 3.0:
                hits.append({
                    "channel": ch_name,
                    "lattice": lbl,
                    "bin": [int(ky), int(kx)],
                    "N": N,
                    "psd_ratio": round(ratio, 2),
                    "sharpness": round(sharpness, 2),
                    "amp_rms": round(amp_rms, 5),
                })

    hits.sort(key=lambda h: -h["psd_ratio"])
    return {
        "detector": "D1_fft_lattice",
        "status": "FAIL" if hits else "PASS",
        "tile_N": N,
        "tiles_used": len(chosen),
        "smooth_mode": used_smooth,
        "max_ratio": round(worst_ratio, 2),
        "max_amp_rms": round(worst_amp, 5),
        "max_label": worst_label,
        "hits": hits[:8],
    }


# ---------------------------------------------------------------------------
# D2: Phase-Folded Subpixel/CFA Residual Contrast (mod 2, mod 3, mod 6)
# ---------------------------------------------------------------------------

def _phase_fold_block(
    resid: np.ndarray,
    mask: np.ndarray,
    P: int,
    y0_off: int = 0,
    x0_off: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact P x P phase-fold sum & counts aligned to global (y % P, x % P)."""
    h, w = resid.shape
    hp = (h // P) * P
    wp = (w // P) * P
    if hp == 0 or wp == 0:
        return np.zeros((P, P), dtype=np.float64), np.zeros((P, P), dtype=np.int64)
    m_trim = mask[:hp, :wp]
    r_trim = np.where(m_trim, resid[:hp, :wp], 0.0)
    sums = r_trim.reshape(hp // P, P, wp // P, P).sum(axis=(0, 2), dtype=np.float64)
    cnts = m_trim.reshape(hp // P, P, wp // P, P).sum(axis=(0, 2), dtype=np.int64)
    # Handle any trailing remainder rows/cols (< P) cleanly
    if hp < h:
        for ry in range(h - hp):
            m_row = mask[hp + ry, :wp].reshape(wp // P, P)
            r_row = np.where(m_row, resid[hp + ry, :wp].reshape(wp // P, P), 0.0)
            sums[ry, :] += r_row.sum(axis=0, dtype=np.float64)
            cnts[ry, :] += m_row.sum(axis=0, dtype=np.int64)
    if wp < w:
        for rx in range(w - wp):
            m_col = mask[:hp, wp + rx].reshape(hp // P, P)
            r_col = np.where(m_col, resid[:hp, wp + rx].reshape(hp // P, P), 0.0)
            sums[:, rx] += r_col.sum(axis=0, dtype=np.float64)
            cnts[:, rx] += m_col.sum(axis=0, dtype=np.int64)
    if hp < h and wp < w:
        m_c = mask[hp:, wp:]
        r_c = np.where(m_c, resid[hp:, wp:], 0.0)
        sums[:h - hp, :w - wp] += r_c
        cnts[:h - hp, :w - wp] += m_c.astype(np.int64)
    if y0_off or x0_off:
        sums = np.roll(sums, shift=(y0_off % P, x0_off % P), axis=(0, 1))
        cnts = np.roll(cnts, shift=(y0_off % P, x0_off % P), axis=(0, 1))
    return sums, cnts


def run_d2_phase_fold(
    opp: dict[str, np.ndarray],
    scale: float = 0.0,
    cfa: str = "auto",
    ptp_thresh: float = 0.0022,
    z_thresh: float = 6.0,
) -> dict[str, Any]:
    """
    D2: Phase-fold residual (I - box_P(I)) modulo P in smooth/bokeh/ramp regions
    with quadrant phase-consistency verification.
    """
    period_list = [2, 3, 6]
    if abs(scale - 2.0) < 0.1 or scale == 0.0:
        period_list.append(4)
    if cfa in ("xtrans", "auto") and (abs(scale - 1.5) < 0.1 or scale == 0.0):
        period_list.append(9)
    if cfa in ("xtrans", "auto") and (abs(scale - 2.0) < 0.1 or scale == 0.0):
        period_list.append(12)
    periods = tuple(sorted(set(period_list)))
    y = opp["Y"]
    H, W = y.shape
    hits = []
    worst_ptp = 0.0
    worst_label = "none"

    for P in periods:
        if H < 4 * P or W < 4 * P:
            continue
        mask = _smooth_mask(y, blur_k=max(P, 4), grad_thresh=0.018)
        n_valid = int(np.sum(mask))
        min_cell_px = max(16, 4 * P)
        if n_valid < P * P * min_cell_px:
            continue

        h2, w2 = H // 2, W // 2
        quad_slices = [
            (slice(0, h2), slice(0, w2)),
            (slice(0, h2), slice(w2, W)),
            (slice(h2, H), slice(0, w2)),
            (slice(h2, H), slice(w2, W)),
        ]

        for ch_name in ("Y", "RG", "BG"):
            ch = opp[ch_name]
            # Exact P x P box-mean subtraction annihilates constants & linear ramps,
            # while passing 100% of any zero-mean period-P pattern!
            resid = ch - uniform_filter(ch, size=P, mode="reflect")

            # Global P x P phase table (vectorized exact)
            sums, counts = _phase_fold_block(resid, mask, P)
            if int(np.min(counts)) < min_cell_px:
                continue
            M = sums / np.maximum(counts, 1)

            M = M - float(np.mean(M))
            ptp = float(np.max(M) - np.min(M))
            rms = float(np.std(M))
            # Fast exact-equivalent std (stride-2 subsample on huge >4MP frames avoids 700MB fancy-index copy)
            if H * W > 4_000_000:
                rm_s = resid[::2, ::2][mask[::2, ::2]]
                sigma_r = float(np.std(rm_s)) if rm_s.size > 64 else float(np.std(resid[mask]))
            else:
                sigma_r = float(np.std(resid[mask]))
            se = sigma_r / math.sqrt(max(1.0, float(np.min(counts))))
            z = rms / max(se, 1e-12)

            # Quadrant phase consistency: check how many quadrants agree in sign/pattern with M
            q_agree = 0
            q_populated = 0
            m_norm = float(np.linalg.norm(M))
            for sy, sx in quad_slices:
                qm = mask[sy, sx]
                if int(np.sum(qm)) < P * P * max(8, min_cell_px // 4):
                    continue
                q_populated += 1
                qr = resid[sy, sx]
                q_sums, q_cnts = _phase_fold_block(qr, qm, P, y0_off=sy.start % P, x0_off=sx.start % P)
                if int(np.min(q_cnts)) > 0:
                    MQ = q_sums / q_cnts
                    MQ -= float(np.mean(MQ))
                    qn = float(np.linalg.norm(MQ))
                    q_ptp = float(np.max(MQ) - np.min(MQ))
                    cos_sim = float(np.sum(M * MQ)) / max(m_norm * qn, 1e-12)
                    if cos_sim >= 0.45 and q_ptp >= ptp_thresh * 0.55:
                        q_agree += 1

            consistent = (q_agree >= 2) or (q_populated <= 1 and ptp >= ptp_thresh * 1.2)

            if ptp > worst_ptp and z >= z_thresh * 0.5:
                worst_ptp = ptp
                worst_label = f"{ch_name}:mod{P}"

            if ptp >= ptp_thresh and z >= z_thresh and consistent:
                hits.append({
                    "channel": ch_name,
                    "period": P,
                    "phase_ptp": round(ptp, 5),
                    "phase_rms": round(rms, 5),
                    "z_score": round(z, 2),
                    "quads_agree": f"{q_agree}/{q_populated}",
                })

    hits.sort(key=lambda h: -h["phase_ptp"])
    return {
        "detector": "D2_phase_fold",
        "status": "FAIL" if hits else "PASS",
        "max_ptp": round(worst_ptp, 5),
        "max_label": worst_label,
        "hits": hits[:8],
    }


# ---------------------------------------------------------------------------
# D3: Periodic Block / Tile / Stripe Boundary Grating
# ---------------------------------------------------------------------------

def run_d3_block_boundaries(
    opp: dict[str, np.ndarray],
    periods: tuple[int, ...] = (16, 32, 64, 128, 192, 256, 384),
    step_ratio_thresh: float = 2.6,
    step_excess_thresh: float = 0.0014,
    jump_ratio_thresh: float = 1.28,
    jump_excess_thresh: float = 0.0014,
    seam_rows: list[int] | None = None,
    seam_cols: list[int] | None = None,
) -> dict[str, Any]:
    """
    D3: Detect periodic block/tile/stripe boundaries (signed step, unsigned edge jump, 1px crease),
    plus optional explicit architectural seam coordinates (e.g. Sony ARW6 x=5024 or dynamic stripe_h1).
    """
    y = opp["Y"]
    H, W = y.shape
    non_clip = (y > 0.004) & (y < 0.985)
    hits = []
    worst_score = 0.0
    worst_label = "none"

    for ch_name in ("Y", "RG", "BG"):
        ch = opp[ch_name]
        for axis_name, arr, nc, exp_seams in (
            ("row", ch, non_clip, seam_rows or []),
            ("col", ch.T, non_clip.T, seam_cols or []),
        ):
            L, M = arr.shape
            if L < 48 or M < 16:
                continue
            # Diff between line i and line i-1 -> length L-1, index i corresponds to boundary at line i (1..L-1)
            diff = arr[1:, :] - arr[:-1, :]
            pair_ok = nc[1:, :] & nc[:-1, :]
            cnt = np.sum(pair_ok, axis=1, dtype=np.int64)
            valid_line = cnt >= max(8, M // 6)

            # Signed mean step across line (accumulate in float64 without full-frame float64 copy)
            diff_masked = np.where(pair_ok, diff, np.float32(0.0))
            safe_cnt = np.maximum(cnt, 1).astype(np.float64)
            signed_step = np.sum(diff_masked, axis=1, dtype=np.float64) / safe_cnt
            abs_step = np.abs(signed_step)
            # Split-half signed steps for single-boundary coherence check
            half = M // 2
            cnt_l = np.maximum(np.sum(pair_ok[:, :half], axis=1, dtype=np.int64), 1).astype(np.float64)
            cnt_r = np.maximum(np.sum(pair_ok[:, half:], axis=1, dtype=np.int64), 1).astype(np.float64)
            step_l = np.sum(diff_masked[:, :half], axis=1, dtype=np.float64) / cnt_l
            step_r = np.sum(diff_masked[:, half:], axis=1, dtype=np.float64) / cnt_r

            # Unsigned jump (catches zero-mean AC/variance block seams)
            abs_jump = np.sum(np.abs(diff_masked), axis=1, dtype=np.float64) / safe_cnt

            # 1px fence crease: |arr[i] - 0.5*(arr[i-1] + arr[i+1])| for i in 1..L-2
            crease_raw = arr[1:-1, :] - np.float32(0.5) * (arr[:-2, :] + arr[2:, :])
            c_ok = nc[1:-1, :] & nc[:-2, :] & nc[2:, :]
            c_cnt_raw = np.sum(c_ok, axis=1, dtype=np.int64)
            c_cnt = np.maximum(c_cnt_raw, 1).astype(np.float64)
            abs_crease = np.abs(np.sum(np.where(c_ok, crease_raw, np.float32(0.0)), axis=1, dtype=np.float64) / c_cnt)
            c_valid = c_cnt_raw >= max(8, M // 6)

            for P in periods:
                # Boundary indices b = k * P (in 1..L-2) -> index into diff is b-1
                b_list = [k * P for k in range(1, (L - 1) // P + 1) if k * P < L - 1]
                b_list = [b for b in b_list if valid_line[b - 1]]
                if not b_list:
                    continue
                # Require >= 2 boundaries to prove periodicity (avoid single scene-edge FP at H/2=384;
                # single architectural seams like Sony ARW6 x=5024 use explicit seam_rows/seam_cols)
                if len(b_list) < 2:
                    continue

                # Compute local background ratio & excess around each boundary (radius 3..min(20, P//2-1))
                rad_hi = min(24, max(6, P // 2 - 1))
                step_ratios, step_excesses = [], []
                jump_ratios, jump_excesses = [], []
                crease_ratios, crease_excesses = [], []
                coherent_cnt = 0

                for b in b_list:
                    idx = b - 1
                    lo = max(0, idx - rad_hi)
                    hi = min(len(abs_step), idx + rad_hi + 1)
                    nb = [j for j in range(lo, hi) if abs(j - idx) >= 2 and valid_line[j]]
                    if len(nb) < 4:
                        continue
                    bg_s = float(np.median(abs_step[nb]))
                    bg_j = float(np.median(abs_jump[nb]))
                    val_s = float(abs_step[idx])
                    val_j = float(abs_jump[idx])
                    step_ratios.append(val_s / max(bg_s, 1e-6))
                    step_excesses.append(val_s - bg_s)
                    jump_ratios.append(val_j / max(bg_j, 1e-6))
                    jump_excesses.append(val_j - bg_j)

                    # Left/right coherence for signed step
                    sl, sr = float(step_l[idx]), float(step_r[idx])
                    if sl * sr > 0.0 and min(abs(sl), abs(sr)) >= step_excess_thresh * 0.7:
                        coherent_cnt += 1

                    # Crease at line b (index b-1 in crease array) and b-1
                    if idx < len(abs_crease) and c_valid[idx]:
                        c_nb = [j for j in range(lo, min(len(abs_crease), hi)) if abs(j - idx) >= 2 and c_valid[j]]
                        if len(c_nb) >= 4:
                            bg_c = float(np.median(abs_crease[c_nb]))
                            val_c = float(abs_crease[idx])
                            crease_ratios.append(val_c / max(bg_c, 1e-6))
                            crease_excesses.append(val_c - bg_c)

                if not step_ratios:
                    continue

                med_sr = float(np.median(step_ratios))
                med_se = float(np.median(step_excesses))
                med_jr = float(np.median(jump_ratios))
                med_je = float(np.median(jump_excesses))
                med_cr = float(np.median(crease_ratios)) if crease_ratios else 0.0
                med_ce = float(np.median(crease_excesses)) if crease_excesses else 0.0

                single_bound = (len(step_ratios) == 1)
                # Single-boundary guard (e.g. one 192px stripe seam in a 384px crop): require strong coherence & higher ratio
                s_hit = (med_sr >= (step_ratio_thresh * (1.8 if single_bound else 1.0))
                         and med_se >= (step_excess_thresh * (1.3 if single_bound else 1.0))
                         and (coherent_cnt >= max(1, (len(step_ratios) + 1) // 2)))
                j_hit = (not single_bound) and (med_jr >= jump_ratio_thresh) and (med_je >= jump_excess_thresh)
                c_hit = (not single_bound) and (med_cr >= step_ratio_thresh) and (med_ce >= step_excess_thresh)

                cand_score = max(
                    med_sr if med_se >= step_excess_thresh * 0.5 else 0.0,
                    med_jr * 2.0 if med_je >= jump_excess_thresh * 0.5 else 0.0,
                    med_cr if med_ce >= step_excess_thresh * 0.5 else 0.0,
                )
                if cand_score > worst_score:
                    worst_score = cand_score
                    worst_label = f"{ch_name}:{axis_name}_P{P}"

                if s_hit or j_hit or c_hit:
                    kinds = []
                    if s_hit: kinds.append(f"step({med_sr:.2f}x,{med_se:.4f})")
                    if j_hit: kinds.append(f"jump({med_jr:.2f}x,{med_je:.4f})")
                    if c_hit: kinds.append(f"crease({med_cr:.2f}x,{med_ce:.4f})")
                    hits.append({
                        "channel": ch_name,
                        "axis": axis_name,
                        "period": P,
                        "n_bounds": len(step_ratios),
                        "kinds": "+".join(kinds),
                        "step_ratio": round(med_sr, 2),
                        "step_excess": round(med_se, 5),
                        "jump_ratio": round(med_jr, 2),
                        "jump_excess": round(med_je, 5),
                    })

            # Explicit architectural seams (e.g. Sony ARW6 asymmetric tile x=5024, streaming stripe seams)
            for b in exp_seams:
                if not (4 <= b < L - 3) or not valid_line[b - 1]:
                    continue
                idx = b - 1
                lo = max(0, idx - 24)
                hi = min(len(abs_step), idx + 25)
                nb = [j for j in range(lo, hi) if abs(j - idx) >= 2 and valid_line[j]]
                if len(nb) < 4:
                    continue
                bg_s = float(np.median(abs_step[nb]))
                bg_j = float(np.median(abs_jump[nb]))
                sr_v = float(abs_step[idx]) / max(bg_s, 1e-6)
                se_v = float(abs_step[idx]) - bg_s
                jr_v = float(abs_jump[idx]) / max(bg_j, 1e-6)
                je_v = float(abs_jump[idx]) - bg_j
                sl, sr_h = float(step_l[idx]), float(step_r[idx])
                coh_ok = (sl * sr_h > 0.0) and (min(abs(sl), abs(sr_h)) >= step_excess_thresh * 0.8)
                if sr_v >= step_ratio_thresh * 1.8 and se_v >= step_excess_thresh * 1.3 and coh_ok:
                    hits.append({
                        "channel": ch_name,
                        "axis": axis_name,
                        "period": f"seam@{b}",
                        "n_bounds": 1,
                        "kinds": f"explicit_seam({sr_v:.2f}x,{se_v:.4f})",
                        "step_ratio": round(sr_v, 2),
                        "step_excess": round(se_v, 5),
                        "jump_ratio": round(jr_v, 2),
                        "jump_excess": round(je_v, 5),
                    })

    hits.sort(key=lambda h: -(h["step_ratio"] + h["jump_ratio"]))
    return {
        "detector": "D3_block_boundary",
        "status": "FAIL" if hits else "PASS",
        "max_score": round(worst_score, 2),
        "max_label": worst_label,
        "hits": hits[:8],
    }


# ---------------------------------------------------------------------------
# D4: 1D Narrowband Row / Column Banding (ADC / C13 Horizontal/Vertical Grating)
# ---------------------------------------------------------------------------

def run_d4_1d_banding(
    opp: dict[str, np.ndarray],
    ratio_thresh: float = 8.0,
    amp_thresh: float = 0.0012,
    max_period_px: float = 16.0,
) -> dict[str, Any]:
    """
    D4: Narrowband high-frequency (P <= 16 px) spectral spike in detrended 1D row-mean /
    col-mean profiles, computed over cross-axis smooth pixels (rejecting 2D weaves/bricks
    while keeping 100% of 1D banding at any amplitude) and verified with split-half
    cross-spectral phase coherence.
    """
    y = opp["Y"]
    H, W = y.shape
    non_clip = (y > 0.004) & (y < 0.985)
    # Cross-axis gradient masks: 1D row banding has ZERO horizontal gradient dx, while
    # 2D cloth weave / brick / high-freq texture has strong |dx| and gets excluded!
    dx_y = np.abs(np.diff(y, axis=1, prepend=y[:, :1]))
    dy_y = np.abs(np.diff(y, axis=0, prepend=y[:1, :]))
    dx_smooth = uniform_filter(dx_y, size=(3, 5), mode="reflect") < 0.025
    dy_smooth = uniform_filter(dy_y, size=(5, 3), mode="reflect") < 0.025
    mask_row = non_clip & dx_smooth
    mask_col = non_clip & dy_smooth

    hits = []
    worst_ratio = 0.0
    worst_amp = 0.0
    worst_label = "none"

    for ch_name in ("Y", "RG", "BG"):
        ch = opp[ch_name]
        for axis_name, arr, nc in (("row_banding", ch, mask_row), ("col_banding", ch.T, mask_col.T)):
            L, M = arr.shape
            if L < 64 or M < 32:
                continue
            half = M // 2

            def prof_1d(sub_a: np.ndarray, sub_nc: np.ndarray) -> np.ndarray:
                c = np.sum(sub_nc, axis=1, dtype=np.int64)
                s = np.sum(np.where(sub_nc, sub_a, np.float32(0.0)), axis=1, dtype=np.float64)
                p = np.where(c >= max(4, sub_a.shape[1] // 12), s / np.maximum(c, 1), np.nan)
                if np.all(np.isnan(p)):
                    return np.zeros(L, dtype=np.float64)
                nans = np.isnan(p)
                if np.any(nans):
                    idx = np.arange(L)
                    p[nans] = np.interp(idx[nans], idx[~nans], p[~nans])
                # Detrend low-frequency scene illumination (sigma=5 preserves P <= 16px cleanly)
                return p - gaussian_filter1d(p, sigma=min(5.0, L / 12.0), mode="reflect")

            p_full = prof_1d(arr, nc)
            p_left = prof_1d(arr[:, :half], nc[:, :half])
            p_right = prof_1d(arr[:, half:], nc[:, half:])

            win = np.hanning(L)
            win_sum = float(np.sum(win))

            F = np.fft.rfft(p_full * win)
            FL = np.fft.rfft(p_left * win)
            FR = np.fft.rfft(p_right * win)
            psd = F.real * F.real + F.imag * F.imag
            psd_l = FL.real * FL.real + FL.imag * FL.imag
            psd_r = FR.real * FR.real + FR.imag * FR.imag

            n_bins = len(psd)
            # Inspect true grating/banding periods <= max_period_px (e.g. 2..16 px;
            # longer periodic seams 16..384 px are checked by D3 block/stripe boundaries)
            k_min = max(4, int(math.ceil(L / max_period_px)))
            best_local = None

            for k in range(k_min, n_bins):
                lo1, hi1 = max(k_min, k - 16), max(k_min, k - 3)
                lo2, hi2 = min(n_bins, k + 4), min(n_bins, k + 17)
                nb_vals = np.concatenate([psd[lo1:hi1], psd[lo2:hi2]])
                if len(nb_vals) < 6:
                    continue
                bg = float(np.median(nb_vals))
                ratio = float(psd[k]) / max(bg, 1e-18)

                is_nyq = (L % 2 == 0 and k == n_bins - 1)
                amp_1d = math.sqrt(max(0.0, float(psd[k]) - bg)) / (win_sum * (1.0 if is_nyq else 0.5))

                cross = FL[k] * np.conj(FR[k])
                coh = float(cross.real) / max(math.sqrt(float(psd_l[k] * psd_r[k])), 1e-18)
                bg_l = float(np.median(np.concatenate([psd_l[lo1:hi1], psd_l[lo2:hi2]])))
                bg_r = float(np.median(np.concatenate([psd_r[lo1:hi1], psd_r[lo2:hi2]])))
                rl = float(psd_l[k]) / max(bg_l, 1e-18)
                rr = float(psd_r[k]) / max(bg_r, 1e-18)

                if ratio > worst_ratio and amp_1d >= amp_thresh * 0.5 and coh > 0.3:
                    worst_ratio = ratio
                    worst_amp = amp_1d
                    worst_label = f"{ch_name}:{axis_name}(P={L/k:.1f}px)"

                if ratio >= ratio_thresh and amp_1d >= amp_thresh and coh >= 0.50 and min(rl, rr) >= 4.0:
                    period_px = float(L) / float(k)
                    cand = {
                        "channel": ch_name,
                        "axis": axis_name,
                        "period_px": round(period_px, 2),
                        "freq": round(float(k) / float(L), 4),
                        "psd_ratio": round(ratio, 2),
                        "amp_1d": round(amp_1d, 5),
                        "split_coh": round(coh, 3),
                    }
                    if best_local is None or cand["psd_ratio"] > best_local["psd_ratio"]:
                        best_local = cand
            if best_local is not None:
                hits.append(best_local)

    hits.sort(key=lambda h: -h["psd_ratio"])
    return {
        "detector": "D4_1d_banding",
        "status": "FAIL" if hits else "PASS",
        "max_ratio": round(worst_ratio, 2),
        "max_amp": round(worst_amp, 5),
        "max_label": worst_label,
        "hits": hits[:8],
    }


# ---------------------------------------------------------------------------
# Combined Analyzer
# ---------------------------------------------------------------------------

def analyze_rgb(
    rgb: np.ndarray,
    scale: float = 0.0,
    cfa: str = "auto",
    label: str = "",
    seam_rows: list[int] | None = None,
    seam_cols: list[int] | None = None,
) -> dict[str, Any]:
    opp = to_opponent(rgb)
    d1 = run_d1_fft_lattice(opp, scale=scale, cfa=cfa)
    d2 = run_d2_phase_fold(opp, scale=scale, cfa=cfa)
    d3 = run_d3_block_boundaries(opp, seam_rows=seam_rows, seam_cols=seam_cols)
    d4 = run_d4_1d_banding(opp)
    dets = [d1, d2, d3, d4]
    failed = [d["detector"] for d in dets if d["status"] == "FAIL"]
    return {
        "label": label,
        "shape": [int(rgb.shape[0]), int(rgb.shape[1]), int(rgb.shape[2])],
        "scale": scale,
        "cfa": cfa,
        "verdict": "FAIL" if failed else "PASS",
        "failed_detectors": failed,
        "D1": d1,
        "D2": d2,
        "D3": d3,
        "D4": d4,
    }


def analyze_file(
    path: str | Path,
    scale: float = 0.0,
    cfa: str = "auto",
    linear: bool = False,
    seam_rows: list[int] | None = None,
    seam_cols: list[int] | None = None,
) -> dict[str, Any]:
    rgb = load_rgb_float(path, linear=linear)
    return analyze_rgb(rgb, scale=scale, cfa=cfa, label=str(path), seam_rows=seam_rows, seam_cols=seam_cols)


# ---------------------------------------------------------------------------
# Self-Calibration Suite (6 Positive Controls @ 0.3% & 0.8% + Negative Controls)
# ---------------------------------------------------------------------------

def _make_clean_base(H: int = 768, W: int = 768, seed: int = 42) -> np.ndarray:
    """Smooth natural-like photo with sky/bokeh gradients, crisp diagonal & curved edges, and mild shot noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    yn = yy / float(H)
    xn = xx / float(W)
    # Smooth sky + warm bokeh gradient
    r = 0.25 + 0.35 * yn + 0.12 * np.sin(2.0 * np.pi * xn) * np.cos(1.5 * np.pi * yn)
    g = 0.28 + 0.30 * yn + 0.10 * np.cos(1.7 * np.pi * xn) * np.sin(1.2 * np.pi * yn)
    b = 0.38 + 0.20 * (1.0 - yn) + 0.08 * np.sin(1.3 * np.pi * (xn + yn))
    # Add crisp diagonal & circular objects (strong natural edges)
    circ = np.clip((np.hypot(xx - 0.65 * W, yy - 0.55 * H) - 110.0) / 3.0, 0.0, 1.0)
    diag = np.clip(((xx - 0.3 * W) * 0.72 + (yy - 0.3 * H) * 0.69) / 2.5, 0.0, 1.0)
    r = r * (0.55 + 0.45 * circ) + 0.12 * diag
    g = g * (0.60 + 0.40 * circ) + 0.08 * diag
    b = b * (0.50 + 0.50 * circ) + 0.05 * diag
    rgb = np.stack([r, g, b], axis=-1)
    # Realistic fine sensor shot noise (~0.35% sigma)
    rgb += rng.normal(0.0, 0.0035, size=rgb.shape).astype(np.float32)
    return np.clip(rgb, 0.02, 0.95).astype(np.float32)


def _make_negative_periodic_scene(H: int = 768, W: int = 768, seed: int = 77) -> np.ndarray:
    """Clean image containing a strong real periodic fabric weave patch (tilted & localized) + sharp H/V building edges."""
    rgb = _make_clean_base(H, W, seed=seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Strong architectural H/V edge (NOT periodic, single window frame)
    win_mask = (xx > 80) & (xx < 280) & (yy > 100) & (yy < 340)
    rgb[win_mask] = np.clip(rgb[win_mask] * 0.45 + 0.32, 0.02, 0.95)
    # Realistic fine woven fabric patch (localized 300x300 cloth at ~7 deg tilt, 5.4 px pitch, high contrast!)
    cloth = (xx >= 360) & (xx < 680) & (yy >= 340) & (yy < 660)
    th = math.radians(7.3)
    u = xx * math.cos(th) + yy * math.sin(th)
    v = -xx * math.sin(th) + yy * math.cos(th)
    weave = 0.09 * (np.sin(2.0 * np.pi * u / 5.4) + 0.8 * np.sin(2.0 * np.pi * v / 5.4))
    for c in range(3):
        rgb[:, :, c] = np.where(cloth, np.clip(rgb[:, :, c] + weave, 0.02, 0.95), rgb[:, :, c])
    return rgb


def _make_negative_axis_aligned_cloth(H: int = 768, W: int = 768, seed: int = 99) -> np.ndarray:
    """Clean photo with a strong STRICTLY AXIS-ALIGNED 2D fabric weave spanning across center."""
    rgb = _make_clean_base(H, W, seed=seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Cloth shirt spanning x=[180..600] (crosses horizontal midpoint!), y=[220..560], 5.3 px pitch
    cloth = (xx >= 180) & (xx < 600) & (yy >= 220) & (yy < 560)
    weave = 0.08 * (np.sin(2.0 * np.pi * xx / 5.3) + 0.9 * np.sin(2.0 * np.pi * yy / 5.3))
    for c in range(3):
        rgb[:, :, c] = np.where(cloth, np.clip(rgb[:, :, c] + weave, 0.02, 0.95), rgb[:, :, c])
    return rgb


def run_self_test(weave_exrs: list[str] | None = None) -> bool:
    print("=== GRATING QA ORACLE SELF-CALIBRATION ===")
    base = _make_clean_base(768, 768, seed=42)
    H, W, _ = base.shape
    yy, xx = np.mgrid[0:H, 0:W]

    all_ok = True

    # 1. Negative controls (MUST ALL PASS -> 0% FP)
    neg_cases: list[tuple[str, np.ndarray, float, str]] = [
        ("neg_clean_bokeh_edges", base, 0.0, "auto"),
        ("neg_hv_building_and_tilted_weave", _make_negative_periodic_scene(768, 768, seed=77), 0.0, "auto"),
        ("neg_axis_aligned_cloth_center", _make_negative_axis_aligned_cloth(768, 768, seed=99), 0.0, "auto"),
    ]
    for idx, wp in enumerate(weave_exrs or []):
        if Path(wp).is_file():
            tag = Path(wp).parent.name[:24]
            neg_cases.append((f"neg_real_{tag}", load_rgb_float(wp), 1.0, "bayer"))

    print("\n--- Negative Controls (target: 0% FP -> ALL PASS) ---")
    neg_fp = 0
    for name, img, sc, cfa in neg_cases:
        res = analyze_rgb(img, scale=sc, cfa=cfa, label=name)
        ok = (res["verdict"] == "PASS")
        if not ok:
            neg_fp += 1
            all_ok = False
        print(f"  [{'PASS' if ok else 'FAIL(FP)'}] {name:34s} verdict={res['verdict']} "
              f"D1={res['D1']['max_ratio']}({res['D1']['max_amp_rms']}) "
              f"D2={res['D2']['max_ptp']} D3={res['D3']['max_score']} D4={res['D4']['max_ratio']} "
              f"failed={res['failed_detectors']}")

    # 2. Positive controls at BOTH 0.3% and 0.8% amplitude (MUST ALL FAIL/CATCH -> 100% recall!)
    print("\n--- Positive Controls (target: 100% recall @ 0.3% & 0.8% -> ALL CAUGHT) ---")
    pos_caught = 0
    pos_total = 0

    for amp in (0.003, 0.008):
        # P1: Bayer 2px zipper/maze (checkerboard + chroma zipper)
        img1 = base.copy()
        pat1 = amp * np.where(((yy + xx) & 1) == 0, 1.0, -1.0).astype(np.float32)
        img1[:, :, 1] = np.clip(img1[:, :, 1] + pat1, 0.0, 1.0)
        img1[:, :, 0] = np.clip(img1[:, :, 0] - 0.5 * pat1, 0.0, 1.0)

        # P2: X-Trans 6px grid imprint
        img2 = base.copy()
        pat2 = amp * (np.cos(2.0 * np.pi * xx / 6.0) + np.cos(2.0 * np.pi * yy / 6.0)).astype(np.float32) * 0.6
        img2[:, :, 1] = np.clip(img2[:, :, 1] + pat2, 0.0, 1.0)
        img2[:, :, 0] = np.clip(img2[:, :, 0] - pat2, 0.0, 1.0)

        # P3: 1.5x (3:2) 3px polyphase beat
        img3 = base.copy()
        pat3 = amp * (np.cos(2.0 * np.pi * xx / 3.0) + np.cos(2.0 * np.pi * yy / 3.0)).astype(np.float32) * 0.65
        for c in range(3):
            img3[:, :, c] = np.clip(img3[:, :, c] + pat3, 0.0, 1.0)

        # P4: 64px block fence (subtle 1px dark/bright seam at every k*64)
        img4 = base.copy()
        for b in range(64, H, 64):
            img4[b, :, :] = np.clip(img4[b, :, :] - amp, 0.0, 1.0)
        for b in range(64, W, 64):
            img4[:, b, :] = np.clip(img4[:, b, :] - amp, 0.0, 1.0)

        # P5: 192px horizontal streaming stripe step (alternating +/- amp DC step across 192px stripes)
        img5 = base.copy()
        stripe_sign = np.where(((yy // 192) & 1) == 0, 0.5 * amp, -0.5 * amp).astype(np.float32)
        for c in range(3):
            img5[:, :, c] = np.clip(img5[:, :, c] + stripe_sign, 0.0, 1.0)

        # P6: Horizontal 2px ADC/C13 row banding
        img6 = base.copy()
        row_pat = amp * np.where((yy & 1) == 0, 1.0, -1.0).astype(np.float32)
        for c in range(3):
            img6[:, :, c] = np.clip(img6[:, :, c] + row_pat, 0.0, 1.0)

        # P7: X-Trans 1.5x 9px CFA-scale beat
        img7 = base.copy()
        pat7 = amp * (np.cos(2.0 * np.pi * xx / 9.0) + np.cos(2.0 * np.pi * yy / 9.0)).astype(np.float32) * 0.65
        img7[:, :, 1] = np.clip(img7[:, :, 1] + pat7, 0.0, 1.0)
        img7[:, :, 2] = np.clip(img7[:, :, 2] - pat7, 0.0, 1.0)

        cases = [
            (f"pos_bayer_2px_zipper_{amp*100:.1f}pct", img1, 1.0, "bayer", {"D1_fft_lattice", "D2_phase_fold"}),
            (f"pos_xtrans_6px_grid_{amp*100:.1f}pct",  img2, 1.0, "xtrans", {"D1_fft_lattice", "D2_phase_fold"}),
            (f"pos_1p5x_3px_beat_{amp*100:.1f}pct",    img3, 1.5, "bayer", {"D1_fft_lattice", "D2_phase_fold"}),
            (f"pos_64px_block_fence_{amp*100:.1f}pct", img4, 1.0, "bayer", {"D3_block_boundary"}),
            (f"pos_192px_stripe_step_{amp*100:.1f}pct",img5, 1.0, "bayer", {"D3_block_boundary"}),
            (f"pos_2px_row_banding_{amp*100:.1f}pct",  img6, 1.0, "bayer", {"D4_1d_banding", "D1_fft_lattice", "D2_phase_fold"}),
            (f"pos_xtrans15x_9px_{amp*100:.1f}pct",    img7, 1.5, "xtrans", {"D1_fft_lattice", "D2_phase_fold"}),
        ]
        for name, img, sc, cfa, exp_dets in cases:
            pos_total += 1
            res = analyze_rgb(img, scale=sc, cfa=cfa, label=name)
            caught = (res["verdict"] == "FAIL") and bool(set(res["failed_detectors"]) & exp_dets)
            if caught:
                pos_caught += 1
            else:
                all_ok = False
            print(f"  [{'CAUGHT' if caught else 'MISSED'}] {name:34s} dets={res['failed_detectors']} "
                  f"D1={res['D1']['max_ratio']} D2={res['D2']['max_ptp']} D3={res['D3']['max_score']} D4={res['D4']['max_ratio']}")

    print(f"\nCALIBRATION SUMMARY: positive_recall={pos_caught}/{pos_total} ({100.0*pos_caught/max(1,pos_total):.1f}%) | "
          f"negative_FP={neg_fp}/{len(neg_cases)} ({100.0*neg_fp/max(1,len(neg_cases)):.1f}%) | "
          f"RESULT={'PASS' if all_ok else 'FAIL'}")
    return all_ok


def main() -> int:
    ap = argparse.ArgumentParser(description="NijiN.LiteBurstSuite Grating Artifact QA Oracle")
    ap.add_argument("images", nargs="*", help="Image paths to audit (.tif, .jpg, .png, .exr)")
    ap.add_argument("--self-test", action="store_true", help="Run positive & negative calibration self-test")
    ap.add_argument("--weave-exr", action="append", default=[], help="Optional real 04-weave EXR negative control(s)")
    ap.add_argument("--scale", type=float, default=0.0, help="Output scale hint (1, 1.5, 2; 0=check all)")
    ap.add_argument("--cfa", choices=("auto", "bayer", "xtrans"), default="auto")
    ap.add_argument("--linear", action="store_true", help="Treat input TIFF/PNG as linear scene light (apply sRGB OETF)")
    ap.add_argument("--seam-rows", default="", help="Comma-separated explicit row seam coords to check in D3")
    ap.add_argument("--seam-cols", default="", help="Comma-separated explicit col seam coords to check in D3")
    ap.add_argument("--json", dest="json_out", default=None, help="Write detailed JSON report")
    args = ap.parse_args()

    if args.self_test:
        ok = run_self_test(args.weave_exr)
        return 0 if ok else 1

    if not args.images:
        ap.error("Provide image paths or --self-test")

    s_rows = [int(x) for x in args.seam_rows.split(",") if x.strip()]
    s_cols = [int(x) for x in args.seam_cols.split(",") if x.strip()]

    results = []
    any_fail = False
    for p in args.images:
        r = analyze_file(p, scale=args.scale, cfa=args.cfa, linear=args.linear, seam_rows=s_rows, seam_cols=s_cols)
        results.append(r)
        if r["verdict"] != "PASS":
            any_fail = True
        print(f"[{r['verdict']:4s}] {Path(p).name:42s} {r['shape'][1]}x{r['shape'][0]} | "
              f"D1={r['D1']['status']}({r['D1']['max_ratio']}x,{r['D1']['max_amp_rms']}) "
              f"D2={r['D2']['status']}({r['D2']['max_ptp']}) "
              f"D3={r['D3']['status']}({r['D3']['max_score']}) "
              f"D4={r['D4']['status']}({r['D4']['max_ratio']}x) "
              f"{'HITS=' + str(r['failed_detectors']) if r['failed_detectors'] else ''}")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2))
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
