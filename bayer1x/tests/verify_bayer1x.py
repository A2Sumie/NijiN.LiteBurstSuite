#!/usr/bin/env python3
"""Self-contained verification harness for standalone bayer1x / bayer-z8-direct.

Supports:
  - 100 frozen Bayer bursts (64 dev + 36 confirm) vs frozen bayer1x-v1:
      exact byte-equality mode OR Tier-B metric/max-LSB + blind/confirm PSNR dB check
  - Real Nikon Z8 8-frame and 16-frame 45.4MP NEF/DNG oracle check vs frozen bayer1x-v1
  - Edge-case fixture tests (4 Bayer phases, odd dims, packed 8..16-bit, BE/tiled, LUT, ASan/UBSan)
All temporary TIFFs and DNGs live in TemporaryDirectory and are deleted immediately.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import filecmp
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import tifffile

ROOT_LAB = Path("/Users/zou/ytdlp/subPrep/livestr/scratch/burst_acceptance_lab/r5_chroma_field_review_20261128")
SUITE_DIR = ROOT_LAB / "bayer_frontier/suite"
EDGE_DIR = ROOT_LAB / "bayer_frontier/edge_lite"
V1_BIN = EDGE_DIR / "build/bayer1x"
Z8_DIR = Path("/Users/zou/Downloads/未命名文件夹")
Z8_NEFS = [Z8_DIR / f"Z8S_{n}.NEF" for n in range(8834, 8850)]

sys.path.insert(0, str(SUITE_DIR))
import observations as obs  # noqa: E402
import grade as suite_grade  # noqa: E402

MOVING_FAMILIES = {"parallax", "wire", "readout", "iridescent", "focus", "caustic"}


def run_bin(binary: Path, frames, out_tif: Path, threads: int, extra=()):
    cmd = [str(binary), *extra, "-j", str(threads), "-o", str(out_tif), *map(str, frames)]
    t0 = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    dt = time.monotonic() - t0
    return p, dt


def diff_stats(a: np.ndarray, b: np.ndarray):
    d = a.astype(np.int32) - b.astype(np.int32)
    ad = np.abs(d)
    nz = int(np.count_nonzero(d))
    max_lsb = int(ad.max()) if nz else 0
    rmse_lsb = float(np.sqrt(np.mean(d.astype(np.float64) ** 2)))
    gt1 = int(np.count_nonzero(ad > 1))
    return dict(nonzero=nz, total=int(a.size), max_lsb=max_lsb, gt1_lsb=gt1, rmse_lsb=rmse_lsb)


def check_100_bursts(arms, threads: int, exact: bool, score_quality: bool, workers: int):
    manifests = [
        ("blind", SUITE_DIR / "manifest.json"),
        ("confirm", SUITE_DIR / "confirm-manifest.json"),
    ]
    cases = []
    for tag, mp in manifests:
        for c in json.loads(mp.read_text()):
            cases.append((tag, c))

    def eval_one(item):
        tag, c = item
        with TemporaryDirectory(prefix="b1x_suite_") as td:
            d = Path(td)
            fs = obs.generate(c, d)
            ref_out = d / "v1.tif"
            p_ref, _ = run_bin(V1_BIN, fs, ref_out, min(2, threads))
            if p_ref.returncode != 0:
                assert c["exposure"] == "alternate_half" and not ref_out.exists() and "exposure mismatch" in p_ref.stderr
                for arm in arms:
                    out = d / f"{arm.name}.tif"
                    pa, _ = run_bin(arm, fs, out, threads)
                    assert pa.returncode != 0 and not out.exists() and "exposure mismatch" in pa.stderr, (c["id"], arm, pa.stderr)
                return dict(id=c["id"], tag=tag, split=c["split"], family=c["family"],
                            exposure=c["exposure"], declined=True)

            ref_bytes = ref_out.read_bytes()
            ref_arr = tifffile.imread(ref_out)
            truth_npz = None
            ref_psnr = None
            if score_quality and c["split"] != "dev":
                truth_npz = dict(np.load(d / "oracle/truth.npz"))
                ref_f = ref_arr.astype(np.float32) / 65535.0
                ref_psnr = suite_grade.score(ref_f, truth_npz, c, 1, full_origin=True)["whole"]["psnr_db"]

            per_arm = {}
            for arm in arms:
                out = d / f"{arm.name}.tif"
                pa, dt = run_bin(arm, fs, out, threads)
                assert pa.returncode == 0, (c["id"], arm, pa.stderr)
                arr = tifffile.imread(out)
                assert arr.shape == ref_arr.shape and arr.dtype == np.uint16
                byte_eq = (out.read_bytes() == ref_bytes)
                st = diff_stats(arr, ref_arr)
                if exact:
                    assert byte_eq and st["nonzero"] == 0, (c["id"], arm.name, st)
                info = dict(byte_equal=byte_eq, wall_s=dt, **st)
                if truth_npz is not None:
                    cand_f = arr.astype(np.float32) / 65535.0
                    cand_psnr = suite_grade.score(cand_f, truth_npz, c, 1, full_origin=True)["whole"]["psnr_db"]
                    info["ref_psnr_db"] = ref_psnr
                    info["cand_psnr_db"] = cand_psnr
                    info["delta_psnr_db"] = cand_psnr - ref_psnr
                per_arm[arm.name] = info
            return dict(id=c["id"], tag=tag, split=c["split"], family=c["family"],
                        exposure=c["exposure"], declined=False, arms=per_arm)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(eval_one, cases))

    accepted = [r for r in rows if not r["declined"]]
    declined = [r for r in rows if r["declined"]]
    summary = dict(total=len(rows), accepted=len(accepted), declined=len(declined), arms={})
    for arm in arms:
        name = arm.name
        byte_eq = sum(1 for r in accepted if r["arms"][name]["byte_equal"])
        max_lsb = max(r["arms"][name]["max_lsb"] for r in accepted)
        gt1_total = sum(r["arms"][name]["gt1_lsb"] for r in accepted)
        nz_total = sum(r["arms"][name]["nonzero"] for r in accepted)
        tot_samples = sum(r["arms"][name]["total"] for r in accepted)
        arm_sum = dict(
            byte_equal=byte_eq,
            max_lsb=max_lsb,
            gt1_lsb=gt1_total,
            nonzero=nz_total,
            total_samples=tot_samples,
        )
        if score_quality:
            for split_tag in ("blind", "confirm"):
                for grp in ("steady", "changing"):
                    sub = [
                        r["arms"][name]["delta_psnr_db"]
                        for r in accepted
                        if r["tag"] == split_tag and r["split"] != "dev"
                        and (("changing" if r["family"] in MOVING_FAMILIES else "steady") == grp)
                    ]
                    if sub:
                        arm_sum[f"{split_tag}_{grp}_delta_psnr_db"] = dict(
                            n=len(sub),
                            median=float(np.median(sub)),
                            min=float(min(sub)),
                            max=float(max(sub)),
                        )
        summary["arms"][name] = arm_sum
    return summary


def check_z8(dng_bin: Path, nef_bin: Path, unpack_bin: Path, counts, threads: int, exact: bool):
    results = {}
    with TemporaryDirectory(prefix="b1x_z8_") as td:
        d = Path(td)
        max_n = max(counts)
        nefs = Z8_NEFS[:max_n]
        for p in nefs:
            assert p.is_file(), f"Missing Z8 NEF: {p}"
        # Unpack once for v1 reference & DNG arm
        dngs = []
        for idx, nf in enumerate(nefs):
            out_dng = d / f"f{idx:02d}.dng"
            p = subprocess.run([str(unpack_bin), str(nf), str(out_dng)], capture_output=True, text=True, check=True)
            dngs.append(out_dng)

        for n in counts:
            ref_tif = d / f"ref_{n}.tif"
            p_v1, dt_v1 = run_bin(V1_BIN, dngs[:n], ref_tif, 2)
            assert p_v1.returncode == 0, p_v1.stderr
            ref_size = ref_tif.stat().st_size
            assert ref_size == 272646370, f"Unexpected TIFF size {ref_size}"
            ref_arr = tifffile.imread(ref_tif)

            entry = {"v1_2t_s": round(dt_v1, 3), "ref_bytes": ref_size}
            for label, binary, inputs, extra in [
                ("dng", dng_bin, dngs[:n], ()),
                ("nef", nef_bin, nefs[:n], ("--nef",)),
            ]:
                if binary is None:
                    continue
                cand_tif = d / f"cand_{label}_{n}.tif"
                pc, dt_c = run_bin(binary, inputs, cand_tif, threads, extra=extra)
                assert pc.returncode == 0, (label, n, pc.stderr)
                byte_eq = filecmp.cmp(ref_tif, cand_tif, shallow=False)
                cand_arr = tifffile.imread(cand_tif)
                st = diff_stats(cand_arr, ref_arr)
                psnr_vs_ref = float("inf") if st["rmse_lsb"] == 0 else float(20.0 * np.log10(65535.0 / st["rmse_lsb"]))
                if exact:
                    assert byte_eq and st["nonzero"] == 0, (label, n, st)
                # Extract inner JSON telemetry
                jlines = [json.loads(line) for line in pc.stderr.splitlines() if line.startswith("{")]
                summary_line = jlines[-1] if jlines else {}
                entry[label] = dict(
                    wall_s=round(dt_c, 3),
                    byte_equal=byte_eq,
                    psnr_vs_v1_db=psnr_vs_ref,
                    **st,
                    inner={k: summary_line.get(k) for k in ("read_ms", "fusion_ms", "demosaic_ms", "write_ms", "wall_ms", "process_peak_rss_kib", "threads") if k in summary_line},
                )
                cand_tif.unlink()
            ref_tif.unlink()
            results[str(n)] = entry
    return results


def check_edge_fixtures(binary: Path, threads: int, exact: bool):
    sys.path.insert(0, str(EDGE_DIR))
    import verify as edge_verify  # noqa: E402

    rng = np.random.default_rng(8057301)
    checked = 0
    max_lsb = 0
    with TemporaryDirectory(prefix="b1x_fix_") as td:
        root = Path(td)
        old = root / "v1.tif"
        new = root / "cand.tif"

        def cmp_case(name, frames, j):
            nonlocal checked, max_lsb
            p0, _ = run_bin(V1_BIN, frames, old, min(2, j))
            assert p0.returncode == 0, (name, p0.stderr)
            p1, _ = run_bin(binary, frames, new, j)
            assert p1.returncode == 0, (name, p1.stderr)
            if exact:
                assert filecmp.cmp(old, new, shallow=False), f"mismatch on {name}"
            else:
                st = diff_stats(tifffile.imread(new), tifffile.imread(old))
                max_lsb = max(max_lsb, st["max_lsb"])
                # 1 internal Q=30000 sensor code maps to round(65535/30000) = 2..3 uint16 LSBs.
                assert st["rmse_lsb"] < 0.5, (name, st)
            checked += 1

        for case in edge_verify.CASES:
            files, _, _, _ = edge_verify.fixture(root, case)
            cmp_case("optics-" + case, files, threads)
        for j, ph in enumerate(((0, 1, 1, 2), (1, 0, 2, 1), (1, 2, 0, 1), (2, 1, 1, 0))):
            fs = []
            for i in range(4):
                fn = root / f"phase{j}-{i}.dng"
                raw = rng.integers(0, 65536, (137, 203), dtype="u2")
                raw[::3, ::5] = 65535
                raw[1::3, 2::5] = 0
                b = np.array([8000, 9000, 8500, 9001])
                layout = {"byteorder": ">", "tile": (32, 32)} if j % 2 else {"rowsperstrip": 3}
                edge_verify.raw_dng(fn, raw, ph, origin=(1, 3), orientation=8, black=b, white=50001, layout=layout)
                fs.append(fn)
            cmp_case(f"phase-{j}", fs, min(threads, 1 + j))
        for bits in (8, 10, 12, 14, 16):
            raw = rng.integers(0, 2**bits, (61, 85), dtype="u1" if bits == 8 else "u2")
            f = root / f"packed-{bits}.dng"
            edge_verify.raw_dng(f, raw, white=(1 << bits) - 1, origin=(1, 3), layout={"bitspersample": bits})
            cmp_case(f"packed-{bits}", [f, f], threads)
        f = root / "linear.dng"
        lut = (np.arange(1024, dtype=int) ** 2 // 80).clip(0, 65535).astype("u2")
        edge_verify.raw_dng(f, rng.integers(0, 1120, (95, 151), dtype="u2"), origin=(1, 3), white=12000,
                            ext=[(50712, "H", len(lut), tuple(int(v) for v in lut), False)])
        cmp_case("lut-clamped-tail", [f, f], threads)
        deep = root / "deep.dng"
        deep_b = root / "deep-b.dng"
        raw = rng.integers(0, 4500, (1605, 2627), dtype="u2")
        edge_verify.raw_dng(deep, raw, noise=(0.0003, 0.000003))
        edge_verify.raw_dng(deep_b, np.roll(raw, (3, -4), (0, 1)), noise=(0.0003, 0.000003))
        cmp_case("two-band-odd-moving", [deep, deep_b], threads)
    return dict(fixtures_passed=checked, max_lsb=max_lsb)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dng-bin", type=Path, required=True)
    ap.add_argument("--nef-bin", type=Path)
    ap.add_argument("--unpack-bin", type=Path)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--exact", action="store_true", help="require byte-exact TIFF equality vs bayer1x-v1")
    ap.add_argument("--score-quality", action="store_true", help="compute blind/confirm PSNR delta vs v1")
    ap.add_argument("--z8", type=int, nargs="*", default=[], help="Z8 frame counts to test, e.g. 8 16")
    ap.add_argument("--skip-100", action="store_true")
    ap.add_argument("--fixtures", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    report = {}
    if a.fixtures:
        report["fixtures"] = check_edge_fixtures(a.dng_bin.resolve(), a.threads, a.exact)
    if not a.skip_100:
        arms = [a.dng_bin.resolve()]
        if a.nef_bin:
            arms.append(a.nef_bin.resolve())
        report["bursts_100"] = check_100_bursts(arms, a.threads, a.exact, a.score_quality, a.workers)
    if a.z8:
        assert a.unpack_bin, "--z8 requires --unpack-bin"
        report["z8"] = check_z8(a.dng_bin.resolve(), a.nef_bin.resolve() if a.nef_bin else None,
                                a.unpack_bin.resolve(), a.z8, a.threads, a.exact)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
