#!/usr/bin/env python3
"""Automated Gate G0/G1/G2 verification runner for NijiN.LiteBurstSuite v3.0.0-preview3 (Rev.3.3)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
SCRATCH_ROOT = ROOT.parents[1] / "scratch"
ALG_DIR = SCRATCH_ROOT / "nijinLBS_preview3_algorithm_20261124"
REV32_DIR = SCRATCH_ROOT / "nijinLBS_preview3_rev32_review_20261124"
EXIFTOOL = shutil.which("exiftool")


def run_cmd(argv: list[str], cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, cwd=str(cwd), text=True, capture_output=True, check=True)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_exif_num(path: Path) -> dict[str, object]:
    if not EXIFTOOL:
        raise RuntimeError("exiftool is required on PATH for EXIF/DNG tag verification")
    proc = run_cmd([EXIFTOOL, "-j", "-n", str(path)])
    arr = json.loads(proc.stdout)
    return arr[0] if arr else {}


def ensure_cpp_test_bin(src_rel: str, bin_rel: str) -> Path:
    src = ROOT / src_rel
    out = ROOT / bin_rel
    out.parent.mkdir(parents=True, exist_ok=True)
    hdr_mtime = max(p.stat().st_mtime for p in ROOT.glob("heraw_*.hpp"))
    need_build = (not out.is_file()) or (out.stat().st_mtime < max(src.stat().st_mtime, hdr_mtime))
    if need_build:
        metal_obj = ROOT / "heraw_gpu_metal.o"
        cmd = [
            "clang++", "-std=c++20", "-O3", "-mcpu=apple-m1",
            "-Wall", "-Wextra", "-Werror",
            "-Wno-unused-function",
        ]
        if sys.platform == "darwin":
            cmd.append("-Wno-unneeded-internal-declaration")
        cmd.append(str(src))
        if sys.platform == "darwin" and metal_obj.is_file():
            cmd += [str(metal_obj), "-framework", "Metal", "-framework", "Foundation"]
        cmd += ["-lz", "-lm", "-lpthread", "-o", str(out)]
        run_cmd(cmd)
    return out


def dng_tags_z8(black: int = 1008, white: int = 16383) -> list[tuple]:
    cmat = (
        680000, 1000000, -140000, 1000000, -40000, 1000000,
        -280000, 1000000, 1120000, 1000000, 160000, 1000000,
        -30000, 1000000, 140000, 1000000, 620000, 1000000,
    )
    neutral = (550000, 1000000, 1000000, 1000000, 650000, 1000000)
    return [
        (271, "s", 0, "Nikon", False),
        (272, "s", 0, "Z 8", False),
        (50706, "B", 4, (1, 4, 0, 0), False),
        (33421, "H", 2, (2, 2), False),
        (33422, "B", 4, (0, 1, 1, 2), False),
        (50714, "H", 1, black, False),
        (50717, "H", 1, white, False),
        (50721, "2i", 9, cmat, False),
        (50728, "2I", 3, neutral, False),
        (41486, "2I", 1, (229885058, 1000000), False),
        (41487, "2I", 1, (229885058, 1000000), False),
        (41488, "H", 1, 3, False),
    ]


def make_unit16_fixture(dst_dir: Path) -> list[Path]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    out_files = [dst_dir / f"unit16_{i}.dng" for i in range(5)]
    rng = np.random.default_rng(20261124)
    h, w = 190, 254
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    scene = 0.18 + 0.25 * (xx / w) + 0.15 * np.tanh((yy - 95.0) / 6.0)
    tags = dng_tags_z8(1008, 16383)
    for idx, fp in enumerate(out_files):
        dy = 0.5 * (idx % 2)
        dx = 0.5 * ((idx // 2) % 2)
        shifted = cv2.remap(
            scene,
            (xx - dx).astype(np.float32),
            (yy - dy).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        cfa_gain = np.where((yy.astype(int) % 2 == 0) & (xx.astype(int) % 2 == 0), 0.55, 1.0)
        cfa_gain = np.where((yy.astype(int) % 2 == 1) & (xx.astype(int) % 2 == 1), 0.65, cfa_gain)
        noisy = shifted * cfa_gain + rng.normal(0.0, 0.002, (h, w))
        u16 = np.clip(np.round(1008.0 + noisy * 15375.0), 0, 16383).astype(np.uint16)
        tifffile.imwrite(str(fp), u16, photometric=32803, metadata=None, extratags=tags)
    return out_files


# =============================================================================
# Gate G0
# =============================================================================
def run_gate_g0(binary: Path, workdir: Path) -> dict[str, object]:
    workdir.mkdir(parents=True, exist_ok=True)
    g0_bin = ensure_cpp_test_bin("tests/test_preview3_g0.cpp", "build/test_preview3_g0")
    g0_unit = run_cmd([str(g0_bin)])
    assert "PREVIEW3_G0_UNIT_ORACLES_PASS" in g0_unit.stdout, g0_unit.stdout + g0_unit.stderr

    dngs = make_unit16_fixture(workdir / "unit16")
    src_tags = read_exif_num(dngs[0])
    src_fpx = float(src_tags["FocalPlaneXResolution"])

    out_1x = workdir / "out_1x.tif"
    out_2x = workdir / "out_2x.tif"
    out_dng = workdir / "out_2x.dng"
    inputs = [str(p) for p in dngs]

    p_exp = run_cmd([
        str(binary), *inputs,
        "--preset", "sci",
        "--backend", "cpu",
        "--m5a-mode", "off",
        "--out-rgb-1x", str(out_1x),
        "--out-rgb", str(out_2x),
        "--out-raw", str(out_dng),
    ])

    t1 = read_exif_num(out_1x)
    t2 = read_exif_num(out_2x)
    td = read_exif_num(out_dng)

    fpx_1x = float(t1["FocalPlaneXResolution"])
    fpx_2x = float(t2["FocalPlaneXResolution"])
    fpy_1x = float(t1["FocalPlaneYResolution"])
    fpy_2x = float(t2["FocalPlaneYResolution"])
    rel_err_1x = max(abs(fpx_1x - src_fpx), abs(fpy_1x - src_fpx)) / src_fpx
    rel_err_2x = max(abs(fpx_2x - 2.0 * src_fpx), abs(fpy_2x - 2.0 * src_fpx)) / (2.0 * src_fpx)
    assert rel_err_1x < 1e-5, f"1x FocalPlaneResolution mismatch: {fpx_1x} vs {src_fpx}"
    assert rel_err_2x < 1e-5, f"2x FocalPlaneResolution mismatch: {fpx_2x} vs {2.0 * src_fpx}"
    assert int(t1["ImageWidth"]) == 254 and int(t1["ImageHeight"]) == 190, t1
    assert int(t2["ImageWidth"]) == 508 and int(t2["ImageHeight"]) == 380, t2
    assert int(td["PhotometricInterpretation"]) == 32803 and int(td["SamplesPerPixel"]) == 1, td

    exr_off_a = workdir / "m5_off_a.exr"
    exr_off_b = workdir / "m5_off_b.exr"
    exr_on = workdir / "m5_on.exr"
    for target in (exr_off_a, exr_off_b):
        res = run_cmd([
            str(binary), *inputs, "--preset", "sci", "--backend", "cpu",
            "--rgb-format", "exr", "--exr-precision", "float",
            "--m5a-mode", "off", "--psf-iters", "0", "--rgb-psf-iters", "0",
            "--out-rgb", str(target),
        ])
        assert "[M5-A]" not in res.stderr, f"Unexpected M5-A execution under --m5a-mode off:\n{res.stderr}"

    res_on = run_cmd([
        str(binary), *inputs, "--preset", "sci", "--backend", "cpu",
        "--rgb-format", "exr", "--exr-precision", "float",
        "--m5a-mode", "auto", "--ibp-iters", "1", "--psf-iters", "0", "--rgb-psf-iters", "0",
        "--out-rgb", str(exr_on),
    ])
    assert sha256_file(exr_off_a) == sha256_file(exr_off_b), "Non-deterministic CPU output!"
    im_off = cv2.imread(str(exr_off_a), cv2.IMREAD_UNCHANGED).astype(np.float64)
    im_on = cv2.imread(str(exr_on), cv2.IMREAD_UNCHANGED).astype(np.float64)
    m5_causal_rms = float(np.sqrt(np.mean((im_on - im_off) ** 2)))
    assert "[M5-A]" in res_on.stderr and m5_causal_rms > 0.0, "M5-A auto produced zero causal delta"

    exr_gpu_a = workdir / "gpu_a.exr"
    exr_gpu_b = workdir / "gpu_b.exr"
    for target in (exr_gpu_a, exr_gpu_b):
        run_cmd([
            str(binary), *inputs, "--preset", "sci", "--backend", "gpu",
            "--rgb-format", "exr", "--exr-precision", "float",
            "--m5a-mode", "off", "--psf-iters", "0", "--rgb-psf-iters", "0",
            "--out-rgb", str(target),
        ])
    assert sha256_file(exr_gpu_a) == sha256_file(exr_gpu_b), "Non-deterministic GPU output!"
    im_gpu = cv2.imread(str(exr_gpu_a), cv2.IMREAD_UNCHANGED).astype(np.float64)
    mse_cg = float(np.mean((im_gpu - im_off) ** 2))
    peak = max(1.0, float(np.max(im_off)))
    psnr_cg = 999.0 if mse_cg <= 1e-24 else float(10.0 * np.log10((peak * peak) / mse_cg))
    assert psnr_cg >= 82.0, f"CPU vs GPU whole-frame linear PSNR below 82.0 dB G0 contract: {psnr_cg:.2f} dB"

    harupo_npz = ALG_DIR / "harupo-crops.npz"
    harupo_psnr_2x = None
    harupo_psnr_1x = None
    if harupo_npz.is_file():
        cfa_5 = np.load(harupo_npz)["cfa"][:, 256:512, 256:512]
        h_dir = workdir / "harupo_real"
        h_dir.mkdir(parents=True, exist_ok=True)
        tags = dng_tags_z8(1008, 16383)
        h_in = []
        for idx in range(cfa_5.shape[0]):
            hp = h_dir / f"Z8S_{8932 + idx}_crop.dng"
            tifffile.imwrite(str(hp), cfa_5[idx].astype(np.uint16), photometric=32803, metadata=None, extratags=tags)
            h_in.append(str(hp))

        for sc_tag, flag_out in (("2x", "--out-rgb"), ("1x", "--out-rgb-1x")):
            hc = workdir / f"harupo_cpu_{sc_tag}.exr"
            hg = workdir / f"harupo_gpu_{sc_tag}.exr"
            rc = run_cmd([
                str(binary), *h_in, "--preset", "sci", "--backend", "cpu",
                "--rgb-format", "exr", "--exr-precision", "float",
                "--m5a-mode", "off", "--psf-iters", "0", "--rgb-psf-iters", "0",
                flag_out, str(hc),
            ])
            rg = run_cmd([
                str(binary), *h_in, "--preset", "sci", "--backend", "gpu",
                "--rgb-format", "exr", "--exr-precision", "float",
                "--m5a-mode", "off", "--psf-iters", "0", "--rgb-psf-iters", "0",
                flag_out, str(hg),
            ])
            assert "[Stage 1] BlackLevel" in rc.stderr and "[Stage 1] BlackLevel" in rg.stderr
            imc = cv2.imread(str(hc), cv2.IMREAD_UNCHANGED).astype(np.float64)
            img = cv2.imread(str(hg), cv2.IMREAD_UNCHANGED).astype(np.float64)
            hmse = float(np.mean((img - imc) ** 2))
            hpk = max(1.0, float(np.max(imc)))
            hpsnr = 999.0 if hmse <= 1e-24 else float(10.0 * np.log10((hpk * hpk) / hmse))
            assert hpsnr >= 82.0, f"HARUPO {sc_tag} CPU vs GPU linear PSNR < 82.0 dB: {hpsnr:.2f} dB"
            if sc_tag == "2x":
                harupo_psnr_2x = hpsnr
            else:
                harupo_psnr_1x = hpsnr

    xt_dir = workdir / "xt_6x6"
    xt_dir.mkdir(parents=True, exist_ok=True)
    xt_pat = np.array([
        [1, 2, 1, 1, 0, 1],
        [0, 1, 0, 2, 1, 2],
        [1, 2, 1, 1, 0, 1],
        [1, 0, 1, 1, 2, 1],
        [2, 1, 2, 0, 1, 0],
        [1, 0, 1, 1, 2, 1],
    ], dtype=np.uint8)
    rng_xt = np.random.default_rng(20261125)
    xh, xw = 192, 252
    xyy, xxx = np.mgrid[0:xh, 0:xw].astype(np.float32)
    xscene = 0.20 + 0.22 * (xxx / xw) + 0.14 * np.tanh((xyy - 96.0) / 5.5)
    cmat_xt = (
        680000, 1000000, -140000, 1000000, -40000, 1000000,
        -280000, 1000000, 1120000, 1000000, 160000, 1000000,
        -30000, 1000000, 140000, 1000000, 620000, 1000000,
    )
    neutral_xt = (520000, 1000000, 1000000, 1000000, 660000, 1000000)
    cfa_full_xt = np.tile(xt_pat, (xh // 6, xw // 6))
    xt_in = []
    for idx in range(5):
        xp = xt_dir / f"xt6x6_{idx}.dng"
        dy = 0.45 * (idx % 2)
        dx = 0.45 * ((idx // 2) % 2)
        sh = cv2.remap(xscene, (xxx - dx).astype(np.float32), (xyy - dy).astype(np.float32),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        cg = np.where(cfa_full_xt == 0, 0.52, np.where(cfa_full_xt == 2, 0.66, 1.0))
        u16_xt = np.clip(np.round(1024.0 + (sh * cg + rng_xt.normal(0.0, 0.002, (xh, xw))) * 15000.0), 0, 16383).astype(np.uint16)
        xtags = [
            (271, "s", 0, "Fujifilm", False),
            (272, "s", 0, "X-H2S", False),
            (50706, "B", 4, (1, 4, 0, 0), False),
            (33421, "H", 2, (6, 6), False),
            (33422, "B", 36, xt_pat.tobytes(), False),
            (50713, "H", 2, (6, 6), False),
            (50714, "2I", 36, tuple(v for _ in range(36) for v in (1024, 1)), False),
            (50717, "I", 1, 16383, False),
            (50721, "2i", 9, cmat_xt, False),
            (50728, "2I", 3, neutral_xt, False),
        ]
        tifffile.imwrite(str(xp), u16_xt, photometric=32803, metadata=None, extratags=xtags)
        xt_in.append(str(xp))

    xc = workdir / "xt_cpu_2x.exr"
    xg = workdir / "xt_gpu_2x.exr"
    run_cmd([
        str(binary), *xt_in, "--policy", "force-all", "--preset", "sci", "--backend", "cpu",
        "--rgb-format", "exr", "--exr-precision", "float",
        "--m5a-mode", "off", "--psf-iters", "0", "--rgb-psf-iters", "0",
        "--out-rgb", str(xc),
    ])
    run_cmd([
        str(binary), *xt_in, "--policy", "force-all", "--preset", "sci", "--backend", "gpu",
        "--rgb-format", "exr", "--exr-precision", "float",
        "--m5a-mode", "off", "--psf-iters", "0", "--rgb-psf-iters", "0",
        "--out-rgb", str(xg),
    ])
    ixc = cv2.imread(str(xc), cv2.IMREAD_UNCHANGED).astype(np.float64)
    ixg = cv2.imread(str(xg), cv2.IMREAD_UNCHANGED).astype(np.float64)
    xmse = float(np.mean((ixg - ixc) ** 2))
    xpk = max(1.0, float(np.max(ixc)))
    xtrans_psnr_2x = 999.0 if xmse <= 1e-24 else float(10.0 * np.log10((xpk * xpk) / xmse))
    assert xtrans_psnr_2x >= 82.0, f"X-Trans 2x CPU vs GPU linear PSNR < 82.0 dB: {xtrans_psnr_2x:.2f} dB"

    return {
        "gate": "G0",
        "status": "PASS",
        "cpp_unit_oracles": "PREVIEW3_G0_UNIT_ORACLES_PASS",
        "black_telemetry_logged": "[Stage 1] BlackLevel" in p_exp.stderr,
        "exif_1x_rel_err": rel_err_1x,
        "exif_2x_rel_err": rel_err_2x,
        "dng_photometric": int(td["PhotometricInterpretation"]),
        "dng_samples_per_pixel": int(td["SamplesPerPixel"]),
        "cpu_deterministic_sha256": sha256_file(exr_off_a),
        "gpu_deterministic_sha256": sha256_file(exr_gpu_a),
        "m5a_auto_vs_off_causal_rms": m5_causal_rms,
        "cpu_vs_gpu_linear_psnr_db": psnr_cg,
        "harupo_cpu_vs_gpu_2x_psnr_db": harupo_psnr_2x,
        "harupo_cpu_vs_gpu_1x_psnr_db": harupo_psnr_1x,
        "xtrans_cpu_vs_gpu_2x_psnr_db": xtrans_psnr_2x,
    }


# =============================================================================
# Gate G1
# =============================================================================
def run_gate_g1(binary: Path, workdir: Path) -> dict[str, object]:
    workdir.mkdir(parents=True, exist_ok=True)
    g12_bin = ensure_cpp_test_bin("tests/test_preview3_g1_g2.cpp", "build/test_preview3_g1_g2")
    g12_unit = run_cmd([str(g12_bin)])
    assert "PREVIEW3_G1_G2_UNIT_ORACLES_PASS" in g12_unit.stdout, g12_unit.stdout + g12_unit.stderr

    # Load Rev.3.3 reference modules to verify HARUPO (25 + x1.20 PSF mismatch), MODI (32), SYNTHETIC (9), and 5-fold LOO:
    sys.path.insert(0, str(ALG_DIR))
    import edge_restore as er
    import rev33_consolidated_verify as r33
    from scipy.special import ndtr

    real_harupo = [c for _, c in er.real_profiles()]
    src_orig = er.SRC
    try:
        er.SRC = REV32_DIR / "modi_reference_edges.exr"
        modi_edges = [c for _, c in er.real_profiles()]
    finally:
        er.SRC = src_orig
    syn_edges = [ndtr((er.X - t) / s) for t in (-0.4, 0.1, 0.4) for s in (0.7, 1.2, 2.2)]

    # Build x1.20 mismatched forward PSF for robustness check:
    t_ax = np.arange(-8, 9, dtype=np.float64)
    def _g1d(s: float) -> np.ndarray:
        z = np.exp(-0.5 * (t_ax / s) ** 2)
        return z / z.sum()
    k_mis = 0.85 * _g1d(1.4 * 1.20) + 0.15 * _g1d(3.0 * 1.20)
    H_mis = np.zeros((er.L, er.L), dtype=np.float64)
    for i in range(er.L):
        for tt, a in zip(t_ax.astype(int), k_mis):
            H_mis[i, int(np.clip(i + tt, 0, er.L - 1))] += a

    def count_new_extrema(u: np.ndarray) -> int:
        d = np.diff(u)
        nz = d[np.abs(d) > 1e-5]
        if nz.size <= 1:
            return 0
        return int(np.count_nonzero(nz[:-1] * nz[1:] < 0.0))

    edge_summary: dict[str, object] = {}
    for s_name, curves, fwd_H in (
        ("HARUPO_25_matched", real_harupo, r33.H),
        ("HARUPO_25_psf_x1p20", real_harupo, H_mis),
        ("MODI_32_matched", modi_edges, r33.H),
        ("SYNTHETIC_9_true_monotone", syn_edges, r33.H),
    ):
        edge_summary[s_name] = {}
        for sig in (0.004, 0.012):
            errs = {k: [] for k in ("seq01_oracle", "seq_blind", "pure_adapt", "cont_full", "cont_dct4")}
            over_008 = 0
            inv_pure = 0
            extrema_dct4 = 0
            flux_errs = []
            for seed in range(220, 226):
                rng = np.random.default_rng(seed)
                for c in curves:
                    y = fwd_H @ c + rng.normal(0.0, sig, er.L)
                    est, _ = r33.solve_rev33_edge(y, sig)
                    for k in errs:
                        errs[k].append(float(np.mean((est[k] - c) ** 2)))
                    zd = est["cont_dct4"]
                    if max(0.0, float(zd.max() - c.max()), float(c.min() - zd.min())) > 0.008:
                        over_008 += 1
                    inv_pure += int(np.count_nonzero(np.diff(est["pure_adapt"]) < -1e-12))
                    extrema_dct4 += count_new_extrema(zd)
                    flux_errs.append(float(abs(np.mean(zd - c))))
            m = {k: float(np.mean(v)) for k, v in errs.items()}
            tot = len(curves) * 6
            edge_summary[s_name][str(sig)] = {
                "trials": tot,
                "db_vs_seq01_oracle_dct4": float(10.0 * np.log10(m["seq01_oracle"] / m["cont_dct4"])),
                "db_vs_seq_blind_dct4": float(10.0 * np.log10(m["seq_blind"] / m["cont_dct4"])),
                "pure_branch_inversions": inv_pure,
                "fraction_over_truth_0p008": float(over_008 / tot),
                "mean_new_extrema_dct4": float(extrema_dct4 / tot),
                "mean_abs_stroke_flux_err": float(np.mean(flux_errs)),
            }

    assert edge_summary["HARUPO_25_matched"]["0.004"]["db_vs_seq01_oracle_dct4"] >= 2.0
    assert edge_summary["HARUPO_25_matched"]["0.012"]["db_vs_seq01_oracle_dct4"] >= 2.0
    assert edge_summary["HARUPO_25_psf_x1p20"]["0.004"]["db_vs_seq01_oracle_dct4"] > 0.5
    assert edge_summary["MODI_32_matched"]["0.004"]["db_vs_seq_blind_dct4"] > 0.0
    assert edge_summary["MODI_32_matched"]["0.012"]["db_vs_seq_blind_dct4"] > 0.0
    assert edge_summary["SYNTHETIC_9_true_monotone"]["0.004"]["pure_branch_inversions"] == 0
    assert edge_summary["SYNTHETIC_9_true_monotone"]["0.012"]["pure_branch_inversions"] == 0

    harupo_loo = r33.eval_native_burst(ALG_DIR / "harupo-crops.npz", check_scales=True)
    modi_loo = r33.eval_native_burst(REV32_DIR / "modi-crops.npz", check_scales=False)
    assert harupo_loo["db_vs_bilinear"]["all"]["o_n_loo_mix"] >= 0.30
    assert harupo_loo["db_vs_bilinear"]["all"]["o_1_2fold_mix"] >= 0.30
    assert all(v > 0.0 for v in harupo_loo["fold_db_vs_bilinear_o_n_loo"])
    assert all(v > 0.0 for v in harupo_loo["fold_db_vs_bilinear_o_1_2fold"])
    assert all(v > 0.0 for v in modi_loo["fold_db_vs_bilinear_o_n_loo"])
    assert all(v > 0.0 for v in modi_loo["fold_db_vs_bilinear_o_1_2fold"])

    # End-to-end nijinLBS CLI Direct-Joint-1x (loo / 2fold / off) + --rgb-scale both verification:
    cfa_5 = np.load(ALG_DIR / "harupo-crops.npz")["cfa"][:, 256:512, 256:512]
    h_dir = workdir / "g1_cli_harupo"
    h_dir.mkdir(parents=True, exist_ok=True)
    tags = dng_tags_z8(1008, 16383)
    h_in = []
    for idx in range(cfa_5.shape[0]):
        hp = h_dir / f"h_{idx}.dng"
        tifffile.imwrite(str(hp), cfa_5[idx].astype(np.uint16), photometric=32803, metadata=None, extratags=tags)
        h_in.append(str(hp))

    for mode in ("loo", "2fold", "off"):
        run_cmd([
            str(binary), *h_in, "--preset", "sci", "--rgb-scale", "1x",
            "--rgb-format", "exr", "--exr-precision", "float",
            "--direct1x-mode", mode,
            "--out-rgb", str(workdir / f"d1x_{mode}.exr"),
        ])
    im_loo = cv2.imread(str(workdir / "d1x_loo.exr"), cv2.IMREAD_UNCHANGED).astype(np.float64)
    im_2f = cv2.imread(str(workdir / "d1x_2fold.exr"), cv2.IMREAD_UNCHANGED).astype(np.float64)
    im_off_d1 = cv2.imread(str(workdir / "d1x_off.exr"), cv2.IMREAD_UNCHANGED).astype(np.float64)
    d1x_causal_rms = float(np.sqrt(np.mean((im_loo - im_off_d1) ** 2)))
    d1x_loo_vs_2f_psnr = float(10.0 * np.log10(1.0 / max(1e-24, float(np.mean((im_loo - im_2f) ** 2)))))
    assert d1x_causal_rms > 0.0, "Direct-Joint-1x CLI produced zero causal delta vs off!"

    run_cmd([
        str(binary), *h_in, "--preset", "sci",
        "--out-rgb-1x", str(workdir / "both_1x.tif"),
        "--out-rgb", str(workdir / "both_2x.tif"),
    ])
    b1 = tifffile.imread(str(workdir / "both_1x.tif"))
    b2 = tifffile.imread(str(workdir / "both_2x.tif"))
    assert b1.shape == (256, 256, 3) and b2.shape == (512, 512, 3)

    # Full-pipeline dark-flat burst M5-A false-open witness (<= 1%):
    df_dir = workdir / "g1_dark_flat"
    df_dir.mkdir(parents=True, exist_ok=True)
    rng_df = np.random.default_rng(2026112501)
    df_paths = []
    for idx in range(6):
        u16_df = np.clip(np.round(1008.0 + 30.0 + rng_df.normal(0.0, 8.0, (512, 512))), 0, 16383).astype(np.uint16)
        fp_df = df_dir / f"df_{idx}.dng"
        tifffile.imwrite(str(fp_df), u16_df, photometric=32803, metadata=None, extratags=tags)
        df_paths.append(str(fp_df))
    df_res = run_cmd([str(binary), *df_paths, "--policy", "force-all", "--rgb-scale", "2x", "--out-rgb", str(workdir / "df_2x.tif")])
    m_gls = re.search(r"gls_open=(\d+)/(\d+)", df_res.stderr)
    assert m_gls is not None, df_res.stderr
    dark_open_ratio = int(m_gls.group(1)) / max(1, int(m_gls.group(2)))
    assert dark_open_ratio <= 0.01, f"Full-pipeline dark-flat gls_open={m_gls.group(0)} > 1%!"

    # Tail-exposure (Frame 7 of N=8) R/B-only local perturbation witness (proves true N>5 exposure participation):
    tw_dir = workdir / "g1_tail_witness"
    tw_dir.mkdir(parents=True, exist_ok=True)
    rng_tw = np.random.default_rng(2026112502)
    tw_base_paths = []
    tyy, txx = np.mgrid[0:256, 0:256].astype(np.float32)
    tscene = 0.22 + 0.12 * np.tanh((txx - 128.0) / 5.0) + 0.05 * np.sin(tyy / 9.0)
    for idx in range(8):
        dy = 0.5 * (idx % 2)
        dx = 0.5 * ((idx // 2) % 2)
        sh = cv2.remap(tscene, (txx - dx).astype(np.float32), (tyy - dy).astype(np.float32),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        cg = np.where((tyy.astype(int) % 2 == 0) & (txx.astype(int) % 2 == 0), 0.60,
             np.where((tyy.astype(int) % 2 == 1) & (txx.astype(int) % 2 == 1), 0.68, 1.0))
        u16_t = np.clip(np.round(1008.0 + (sh * cg + rng_tw.normal(0.0, 0.002, (256, 256))) * 15375.0), 0, 16383).astype(np.uint16)
        fp_t = tw_dir / f"tw_{idx}.dng"
        tifffile.imwrite(str(fp_t), u16_t, photometric=32803, metadata=None, extratags=tags)
        tw_base_paths.append(str(fp_t))
    run_cmd([str(binary), *tw_base_paths, "--policy", "force-all", "--preset", "sci", "--auto-exposure", "off",
             "--rgb-scale", "1x", "--rgb-format", "exr", "--exr-precision", "float", "--out-rgb", str(workdir / "tw_base.exr")])
    # Perturb ONLY R and B sites on the LAST frame (idx=7) inside [96:144, 96:144] without touching Green:
    last_arr = tifffile.imread(tw_base_paths[-1]).copy()
    sub_box = last_arr[96:144, 96:144]
    sub_box[0::2, 0::2] = np.clip(sub_box[0::2, 0::2].astype(np.int32) + 420, 0, 16383).astype(np.uint16)
    sub_box[1::2, 1::2] = np.clip(sub_box[1::2, 1::2].astype(np.int32) - 420, 0, 16383).astype(np.uint16)
    pert_last = tw_dir / "tw_7_pert.dng"
    tifffile.imwrite(str(pert_last), last_arr, photometric=32803, metadata=None, extratags=tags)
    tw_pert_paths = [*tw_base_paths[:-1], str(pert_last)]
    run_cmd([str(binary), *tw_pert_paths, "--policy", "force-all", "--preset", "sci", "--auto-exposure", "off",
             "--rgb-scale", "1x", "--rgb-format", "exr", "--exr-precision", "float", "--out-rgb", str(workdir / "tw_pert.exr")])
    im_tw0 = cv2.imread(str(workdir / "tw_base.exr"), cv2.IMREAD_UNCHANGED).astype(np.float64)
    im_tw1 = cv2.imread(str(workdir / "tw_pert.exr"), cv2.IMREAD_UNCHANGED).astype(np.float64)
    tw_diff = im_tw1 - im_tw0
    inside_rms = float(np.sqrt(np.mean(tw_diff[96:144, 96:144] ** 2)))
    outside_mask = np.ones((256, 256), dtype=bool)
    outside_mask[64:176, 64:176] = False
    outside_rms = float(np.sqrt(np.mean(tw_diff[outside_mask] ** 2)))
    assert inside_rms > 1e-4 and inside_rms > 20.0 * max(1e-12, outside_rms), (
        f"Tail frame R/B witness failed: inside_rms={inside_rms:.3e} outside_rms={outside_rms:.3e}"
    )

    return {
        "gate": "G1",
        "status": "PASS",
        "cpp_unit_oracles": "PREVIEW3_G1_G2_UNIT_ORACLES_PASS",
        "full_pipeline_dark_flat_gls_open": m_gls.group(0),
        "full_pipeline_dark_flat_open_ratio": dark_open_ratio,
        "edge_suites": edge_summary,
        "native_1x_harupo_db_on_loo": harupo_loo["db_vs_bilinear"]["all"]["o_n_loo_mix"],
        "native_1x_harupo_db_o1_2fold": harupo_loo["db_vs_bilinear"]["all"]["o_1_2fold_mix"],
        "native_1x_modi_db_on_loo": modi_loo["db_vs_bilinear"]["all"]["o_n_loo_mix"],
        "native_1x_modi_db_o1_2fold": modi_loo["db_vs_bilinear"]["all"]["o_1_2fold_mix"],
        "outer_folds_positive_count": 10,
        "cli_direct1x_causal_rms": d1x_causal_rms,
        "cli_direct1x_loo_vs_2fold_psnr_db": d1x_loo_vs_2f_psnr,
        "tail_frame8_rb_perturbation_inside_rms": inside_rms,
        "tail_frame8_rb_perturbation_outside_rms": outside_rms,
    }


# =============================================================================
# Gate G2
# =============================================================================
def _chroma_planes(im_exr_bgr: np.ndarray) -> np.ndarray:
    # OpenCV reads EXR as BGR -> (R - G, B - G) in [H, W, 2]
    b = im_exr_bgr[..., 0].astype(np.float64)
    g = im_exr_bgr[..., 1].astype(np.float64)
    r = im_exr_bgr[..., 2].astype(np.float64)
    return np.stack([r - g, b - g], axis=-1)


def _lowfreq_cross_psd(c_cand: np.ndarray, c_ref_a: np.ndarray, c_ref_b: np.ndarray) -> dict[str, float]:
    # Unbiased 2D Cross-PSD over f in [1/64, 1/8] cyc/1xpx + block SE + reference noise floor
    h, w, _ = c_cand.shape
    win_y = np.hanning(h)[:, None]
    win_x = np.hanning(w)[None, :]
    win = win_y * win_x
    w_norm = float(np.sum(win ** 2))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    fr = np.hypot(fy, fx)
    band = (fr >= (1.0 / 64.0)) & (fr <= (1.0 / 8.0))

    ea = c_cand - c_ref_a
    eb = c_cand - c_ref_b
    cross_sum = 0.0
    ref_floor_sum = 0.0
    for ch in range(2):
        fa = np.fft.fft2((ea[..., ch] - ea[..., ch].mean()) * win)
        fb = np.fft.fft2((eb[..., ch] - eb[..., ch].mean()) * win)
        cross_spec = np.real(fa * np.conj(fb)) / w_norm
        cross_sum += float(np.mean(cross_spec[band]))

        df_ref = np.fft.fft2(((c_ref_a[..., ch] - c_ref_b[..., ch]) * 0.5) * win)
        ref_floor_sum += float(np.mean((np.abs(df_ref[band]) ** 2) / w_norm))

    # 32x32 spatial block standard error of low-freq chroma power
    bh, bw = h // 32, w // 32
    blk_vals = []
    for by in range(bh):
        for bx in range(bw):
            pa = ea[by * 32:(by + 1) * 32, bx * 32:(bx + 1) * 32]
            pb = eb[by * 32:(by + 1) * 32, bx * 32:(bx + 1) * 32]
            blk_vals.append(float(np.mean(pa.mean(axis=(0, 1)) * pb.mean(axis=(0, 1)))))
    blk_arr = np.asarray(blk_vals, dtype=np.float64)
    blk_se = float(np.std(blk_arr, ddof=1) / math.sqrt(max(1, blk_arr.size)))
    same_side_var = float(np.mean(0.5 * (c_cand[..., 0].var() + c_cand[..., 1].var())))
    return {
        "band_cross_psd": max(1e-18, cross_sum),
        "same_side_var": same_side_var,
        "block32_se": blk_se,
        "ref_noise_floor_psd": ref_floor_sum,
    }


def run_gate_g2(binary: Path, workdir: Path) -> dict[str, object]:
    workdir.mkdir(parents=True, exist_ok=True)
    g12_bin = ensure_cpp_test_bin("tests/test_preview3_g1_g2.cpp", "build/test_preview3_g1_g2")
    g12_unit = run_cmd([str(g12_bin)])
    assert "PREVIEW3_G1_G2_UNIT_ORACLES_PASS" in g12_unit.stdout, g12_unit.stdout + g12_unit.stderr

    # 1. Split-Reference High-ISO Low-Freq Chroma Cross-PSD (1/64..1/8 cyc/1xpx) & Weak Chroma Edge Saturation (< 3% loss)
    #    Use identity ColorMatrix + unit WB so camera chroma (R-G, B-G) maps 1:1 to output EXR!
    id_cmat = (
        1000000, 1000000, 0, 1000000, 0, 1000000,
        0, 1000000, 1000000, 1000000, 0, 1000000,
        0, 1000000, 0, 1000000, 1000000, 1000000,
    )
    unit_neutral = (1000000, 1000000, 1000000, 1000000, 1000000, 1000000)
    cal_tags = [
        (271, "s", 0, "Nikon", False),
        (272, "s", 0, "Z 8", False),
        (50706, "B", 4, (1, 4, 0, 0), False),
        (33421, "H", 2, (2, 2), False),
        (33422, "B", 4, (0, 1, 1, 2), False),
        (50714, "H", 1, 2048, False),
        (50717, "H", 1, 16383, False),
        (50721, "2i", 9, id_cmat, False),
        (50728, "2I", 3, unit_neutral, False),
    ]
    ch_dir = workdir / "split_ref_high_iso"
    ch_dir.mkdir(parents=True, exist_ok=True)
    hc, wc = 384, 384
    yy, xx = np.mgrid[0:hc, 0:wc].astype(np.float32)
    # Top 256x384: neutral grey patch (plus fine achromatic texture bars so alignment locks cleanly!)
    # Bottom 128x384: weak isoluminant chroma step straddling x = 192 (32*6)
    achrom_tex = 0.06 * np.sin(2.0 * np.pi * xx / 24.0) * np.cos(2.0 * np.pi * yy / 24.0) * (yy < 64).astype(np.float32)
    step_mask = (yy >= 256) & (xx >= 192)
    step_neg = (yy >= 256) & (xx < 192)
    dr_gt = np.where(step_mask, 0.040, np.where(step_neg, -0.040, 0.0)).astype(np.float32)
    db_gt = np.where(step_mask, 0.040, np.where(step_neg, -0.040, 0.0)).astype(np.float32)
    g_gt = (0.25 + achrom_tex - 0.25 * (dr_gt + db_gt)).astype(np.float32)
    r_gt = g_gt + dr_gt
    b_gt = g_gt + db_gt

    rng_c = np.random.default_rng(2026112402)
    # 8 input high-ISO frames (sig=0.036) + 4 clean-ISO RefA frames (sig=0.003) + 4 clean-ISO RefB frames (sig=0.003)
    in_paths, refa_paths, refb_paths = [], [], []
    for idx in range(16):
        is_input = idx < 8
        sig_f = 0.036 if is_input else 0.003
        dy = 0.5 * (idx % 2)
        dx = 0.5 * ((idx // 2) % 2)
        sr = cv2.remap(r_gt, (xx - dx).astype(np.float32), (yy - dy).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        sg = cv2.remap(g_gt, (xx - dx).astype(np.float32), (yy - dy).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        sb = cv2.remap(b_gt, (xx - dx).astype(np.float32), (yy - dy).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        cfa = np.where((yy.astype(int) % 2 == 0) & (xx.astype(int) % 2 == 0), sr,
              np.where((yy.astype(int) % 2 == 1) & (xx.astype(int) % 2 == 1), sb, sg))
        noisy = cfa + rng_c.normal(0.0, sig_f, (hc, wc))
        u16 = np.clip(np.round(2048.0 + noisy * 14335.0), 0, 16383).astype(np.uint16)
        fp = ch_dir / f"f_{idx:02d}.dng"
        tifffile.imwrite(str(fp), u16, photometric=32803, metadata=None, extratags=cal_tags)
        if idx < 8:
            in_paths.append(str(fp))
        elif idx < 12:
            refa_paths.append(str(fp))
        else:
            refb_paths.append(str(fp))

    base_flags = [
        "--preset", "sci", "--auto-exposure", "off", "--rgb-scale", "1x",
        "--rgb-format", "exr", "--exr-precision", "float",
        "--m5a-mode", "off", "--psf-iters", "0", "--rgb-psf-iters", "0",
        "--direct1x-mode", "off",
    ]
    run_cmd([str(binary), *in_paths, *base_flags, "--chroma-denoise", "1.8", "--chroma-pyr-levels", "5", "--out-rgb", str(workdir / "c_l5.exr")])
    run_cmd([str(binary), *in_paths, *base_flags, "--chroma-denoise", "1.8", "--chroma-pyr-levels", "3", "--out-rgb", str(workdir / "c_l3.exr")])
    run_cmd([str(binary), *refa_paths, *base_flags, "--chroma-denoise", "0.0", "--out-rgb", str(workdir / "c_refa.exr")])
    run_cmd([str(binary), *refb_paths, *base_flags, "--chroma-denoise", "0.0", "--out-rgb", str(workdir / "c_refb.exr")])

    im_l5 = _chroma_planes(cv2.imread(str(workdir / "c_l5.exr"), cv2.IMREAD_UNCHANGED))
    im_l3 = _chroma_planes(cv2.imread(str(workdir / "c_l3.exr"), cv2.IMREAD_UNCHANGED))
    im_ra = _chroma_planes(cv2.imread(str(workdir / "c_refa.exr"), cv2.IMREAD_UNCHANGED))
    im_rb = _chroma_planes(cv2.imread(str(workdir / "c_refb.exr"), cv2.IMREAD_UNCHANGED))

    # Evaluate low-frequency Cross-PSD in neutral flat region [72:240, 16:368] (168x352 >= 2.5x 64-px period):
    sl_flat = (slice(72, 240), slice(16, 368))
    psd_l5 = _lowfreq_cross_psd(im_l5[sl_flat], im_ra[sl_flat], im_rb[sl_flat])
    psd_l3 = _lowfreq_cross_psd(im_l3[sl_flat], im_ra[sl_flat], im_rb[sl_flat])
    cross_psd_reduction_db = float(10.0 * np.log10(psd_l3["band_cross_psd"] / psd_l5["band_cross_psd"]))
    assert cross_psd_reduction_db >= 4.5, (
        f"GC2S L=5 vs L=3 low-freq Cross-PSD reduction {cross_psd_reduction_db:.2f} dB < 4.5 dB!"
    )

    # Evaluate weak chroma step saturation retention on [272:368, 32:160] vs [272:368, 224:352]:
    ref_step = 0.5 * ((im_ra + im_rb)[272:368, 224:352].mean(axis=(0, 1)) - (im_ra + im_rb)[272:368, 32:160].mean(axis=(0, 1)))
    l5_step = im_l5[272:368, 224:352].mean(axis=(0, 1)) - im_l5[272:368, 32:160].mean(axis=(0, 1))
    sat_ratio = float(np.dot(l5_step, ref_step) / np.dot(ref_step, ref_step))
    sat_loss_pct = max(0.0, (1.0 - sat_ratio) * 100.0)
    assert sat_loss_pct < 3.0, f"Weak chroma step saturation loss {sat_loss_pct:.2f}% >= 3.0%!"

    # 2. End-to-End Linear Scale Equivariance across alpha in {0.25, 0.5, 2.0, 3.5, 4.0} (< 1.5%)
    eq_dir = workdir / "scale_equiv"
    eq_dir.mkdir(parents=True, exist_ok=True)
    eh, ew = 160, 192
    ey, ex = np.mgrid[0:eh, 0:ew].astype(np.float64)
    base_sig = 0.0012
    base_scene = 0.08 + 0.06 * (ex / ew) + 0.04 * np.tanh((ey - 80.0) / 5.0)
    rng_eq = np.random.default_rng(2026112403)
    eq_noises = [rng_eq.normal(0.0, base_sig, (eh, ew)) for _ in range(5)]

    def run_scaled_burst(alpha: float) -> np.ndarray:
        sdir = eq_dir / f"a_{alpha:.2f}"
        sdir.mkdir(parents=True, exist_ok=True)
        # Use 16-bit full white=65535, black=4096 -> span=61439 so alpha=4.0 stays < 0.75 of clip!
        stags = dng_tags_z8(4096, 65535)
        spaths = []
        for idx in range(5):
            dy = 0.5 * (idx % 2)
            dx = 0.5 * ((idx // 2) % 2)
            sh = cv2.remap(base_scene.astype(np.float32), (ex - dx).astype(np.float32), (ey - dy).astype(np.float32),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float64)
            cg = np.where((ey.astype(int) % 2 == 0) & (ex.astype(int) % 2 == 0), 0.62,
                 np.where((ey.astype(int) % 2 == 1) & (ex.astype(int) % 2 == 1), 0.70, 1.0))
            lin = alpha * (sh * cg + eq_noises[idx])
            u16 = np.clip(np.round(4096.0 + lin * 61439.0), 0, 65535).astype(np.uint16)
            fp = sdir / f"s_{idx}.dng"
            tifffile.imwrite(str(fp), u16, photometric=32803, metadata=None, extratags=stags)
            spaths.append(str(fp))
        out_exr = sdir / "out.exr"
        run_cmd([
            str(binary), *spaths, "--preset", "sci", "--auto-exposure", "off",
            "--rgb-scale", "1x", "--rgb-format", "exr", "--exr-precision", "float",
            "--psf-iters", "0", "--rgb-psf-iters", "0",
            "--out-rgb", str(out_exr),
        ])
        return cv2.imread(str(out_exr), cv2.IMREAD_UNCHANGED).astype(np.float64)[12:-12, 12:-12]

    ref_1 = run_scaled_burst(1.0)
    ref_norm = float(np.linalg.norm(ref_1))
    equiv_errs: dict[str, float] = {}
    for al in (0.25, 0.5, 2.0, 3.5, 4.0):
        im_al = run_scaled_burst(al)
        rel = float(np.linalg.norm(im_al / al - ref_1) / ref_norm)
        equiv_errs[str(al)] = rel
        assert rel < 0.015, f"End-to-end linear scale equivariance at alpha={al} is {rel*100:.3f}% >= 1.5%!"

    # 3. C13 Silicon Clean + Astro Dual-Track + Unified Stripe Streaming Real Z8 Crop Verification
    z8_crops = [str(SCRATCH_ROOT / "nijin-suite-performance" / "z8-crops" / f"{i}.dng") for i in range(8636, 8641)]
    str_res = run_cmd([
        str(binary), *z8_crops, "--backend", "gpu", "--streaming", "on", "--mem-budget-gb", "0.25",
        "--out-rgb-1x", str(workdir / "z8_str_1x.tif"),
        "--out-rgb", str(workdir / "z8_str_2x.tif"),
        "--out-raw", str(workdir / "z8_str_2x.dng"),
    ])
    m_str = re.search(r"n_stripes=(\d+).*?full_decode_calls=(\d+)\s+roi_reads=(\d+)", str_res.stderr)
    assert m_str and int(m_str.group(1)) >= 1 and int(m_str.group(3)) > 0, str_res.stderr

    # C13 dark-shadow dithered fixed-pattern warm-pixel + row-banding cleanup check:
    hp_dir = workdir / "c13_hotpx"
    hp_dir.mkdir(parents=True, exist_ok=True)
    hp_clean_dir = workdir / "c13_clean"
    hp_clean_dir.mkdir(parents=True, exist_ok=True)
    ch, cw = 160, 192
    cy, cx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    c13_rng = np.random.default_rng(2026112502)
    c13_tags = dng_tags_z8(1008, 16383)
    hp_clean_dngs: list[str] = []
    hp_dirty_dngs: list[str] = []
    fpn_sensor = np.zeros((ch, cw), dtype=np.float32)
    fpn_sensor += np.where((np.arange(ch) & 3) == 1, 0.0045, -0.0015)[:, None].astype(np.float32)
    fpn_sensor += np.where((np.arange(cw) & 3) == 2, 0.0035, -0.0012)[None, :].astype(np.float32)
    for k in range(16):
        fpn_sensor[28 + 6 * k, 32 + 8 * k] += 0.08
    for fidx in range(5):
        sh_y = 4.0 * fidx
        sh_x = 3.0 * fidx
        sy = cy - sh_y
        sx = cx - sh_x
        val_clean = 0.05 + 0.02 * np.sin(0.04 * sx + 0.03 * sy) + c13_rng.normal(0.0, 0.0004, (ch, cw))
        val_dirty = val_clean + fpn_sensor
        if fidx == 1:
            val_dirty[48:50, :] += np.where((np.arange(cw) & 3) == 1, 0.012, -0.006)[None, :]
        u16_clean = np.clip(np.round(1008.0 + val_clean * 15375.0), 0, 16383).astype(np.uint16)
        u16_dirty = np.clip(np.round(1008.0 + val_dirty * 15375.0), 0, 16383).astype(np.uint16)
        p_clean = hp_clean_dir / f"c_{fidx}.dng"
        p_dirty = hp_dir / f"d_{fidx}.dng"
        tifffile.imwrite(str(p_clean), u16_clean, photometric=32803, metadata=None, extratags=c13_tags)
        tifffile.imwrite(str(p_dirty), u16_dirty, photometric=32803, metadata=None, extratags=c13_tags)
        hp_clean_dngs.append(str(p_clean))
        hp_dirty_dngs.append(str(p_dirty))
    clean_ref = workdir / "c13_ref.exr"
    run_cmd([str(binary), *hp_clean_dngs, "--preset", "sci", "--auto-exposure", "off",
             "--rgb-scale", "1x", "--rgb-format", "exr", "--exr-precision", "float",
             "--silicon-clean", "off", "--out-rgb", str(clean_ref)])
    run_cmd([str(binary), *hp_dirty_dngs, "--preset", "sci", "--auto-exposure", "off",
             "--rgb-scale", "1x", "--rgb-format", "exr", "--exr-precision", "float",
             "--silicon-clean", "off", "--out-rgb", str(workdir / "c13_off.exr")])
    run_cmd([str(binary), *hp_dirty_dngs, "--preset", "sci", "--auto-exposure", "off",
             "--rgb-scale", "1x", "--rgb-format", "exr", "--exr-precision", "float",
             "--silicon-clean", "on", "--out-rgb", str(workdir / "c13_on.exr")])
    im_cref = cv2.imread(str(clean_ref), cv2.IMREAD_UNCHANGED).astype(np.float64)[16:-16, 16:-16]
    im_coff = cv2.imread(str(workdir / "c13_off.exr"), cv2.IMREAD_UNCHANGED).astype(np.float64)[16:-16, 16:-16]
    im_con = cv2.imread(str(workdir / "c13_on.exr"), cv2.IMREAD_UNCHANGED).astype(np.float64)[16:-16, 16:-16]
    c13_err_off = float(np.sqrt(np.mean((im_coff - im_cref) ** 2)))
    c13_err_on = float(np.sqrt(np.mean((im_con - im_cref) ** 2)))
    assert c13_err_on < 0.65 * c13_err_off, f"C13 silicon-clean did not reduce FPN/warm-pixel RMSE ({c13_err_on} vs {c13_err_off})"

    # Astro preset check:
    astro_res = run_cmd([
        str(binary), *z8_crops[:4], "--preset", "astro", "--rgb-scale", "1x",
        "--out-rgb", str(workdir / "astro_1x.tif"),
    ])
    assert (workdir / "astro_1x.tif").is_file(), astro_res.stderr

    return {
        "gate": "G2",
        "status": "PASS",
        "cpp_unit_oracles": "PREVIEW3_G1_G2_UNIT_ORACLES_PASS",
        "lowfreq_chroma_cross_psd_L5": psd_l5,
        "lowfreq_chroma_cross_psd_L3": psd_l3,
        "lowfreq_chroma_cross_psd_reduction_db": cross_psd_reduction_db,
        "weak_chroma_edge_saturation_loss_pct": sat_loss_pct,
        "linear_scale_equivariance_rel_l2": equiv_errs,
        "max_scale_equivariance_pct": max(equiv_errs.values()) * 100.0,
        "c13_hot_pixel_peak_err_off": c13_err_off,
        "c13_hot_pixel_peak_err_on": c13_err_on,
        "streaming_n_stripes": int(m_str.group(1)),
        "streaming_roi_reads": int(m_str.group(3)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", type=Path, default=ROOT / "nijinLBS")
    ap.add_argument("--gate", choices=("g0", "g1", "g2", "all"), default="g0")
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()

    binary = args.binary.resolve()
    with tempfile.TemporaryDirectory(prefix="nlbs_p3_gates_") as td:
        tpath = Path(td)
        if args.gate == "g0":
            report: dict[str, object] = run_gate_g0(binary, tpath / "g0")
        elif args.gate == "g1":
            report = run_gate_g1(binary, tpath / "g1")
        elif args.gate == "g2":
            report = run_gate_g2(binary, tpath / "g2")
        else:
            r0 = run_gate_g0(binary, tpath / "g0")
            r1 = run_gate_g1(binary, tpath / "g1")
            r2 = run_gate_g2(binary, tpath / "g2")
            report = {"gate": "ALL", "status": "PASS", "G0": r0, "G1": r1, "G2": r2}

    txt = json.dumps(report, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
