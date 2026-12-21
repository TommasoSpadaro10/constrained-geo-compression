#!/usr/bin/env python3
"""Orchestrator for the 6 Wine-Inspired & MRI-Adapted Training Paradigm Experiments.

Runs on `hyperuranion-dev`:
  1. Ensures `datasets/medical_mri/medical_mri_large_eval.bin` and `build/bench_mri_variant` exist.
  2. For each of the 6 paradigms in `python/mri_experiments.json`:
     - Trains `CNNW v7` (2xH12 = 15.7 KB L1) + `CNNW v6` (1xH8 = 11.3 KB L1) via `python/train_mri_paradigms.py`
     - Evaluates in C++ AVX2 via `build/bench_mri_variant` on the full held-out multi-patient/multi-hospital cohort
       (Stanford 128^2 & 256^2 raw complex k-space + Focal Micro-Lesion + 1,024 3D Brain blocks across HH 3T T1/T2/MRA & IOP GE 1.5T)
  3. Writes consolidated Markdown + CSV summary into `experiments/mri_paradigms_run_<ts>/` (gitignored).
"""

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "medical_mri" / "medical_mri_large_eval.bin"
BENCH = ROOT / "build" / "bench_mri_variant"


def read_csv(p: Path) -> List[Dict[str, str]]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize(rows: List[Dict[str, str]]) -> Dict[str, float]:
    ks = [r for r in rows if r["domain"] == "kspace2d"]
    b3 = [r for r in rows if r["domain"] == "brain3d"]
    ks_128 = [r for r in ks if r["subset"] == "Stanford_128"]
    ks_256 = [r for r in ks if r["subset"] == "Stanford_256"]
    les_k = next((r for r in ks if float(r["lesion_psnr_db"]) > 0.0), None)
    les_3 = next((r for r in b3 if float(r["lesion_psnr_db"]) > 0.0), None)
    iop_rows = [r for r in b3 if r["subset"] == "IOP_GE_T1"]

    return {
        "ks_avg_psnr": sum(float(r["mag_psnr_db"]) for r in ks) / max(1, len(ks)),
        "ks_avg_gain": sum(float(r["gain_db"]) for r in ks) / max(1, len(ks)),
        "ks_avg_ssim": sum(float(r["ssim"]) for r in ks) / max(1, len(ks)),
        "ks_128_psnr": sum(float(r["mag_psnr_db"]) for r in ks_128) / max(1, len(ks_128)),
        "ks_256_psnr": sum(float(r["mag_psnr_db"]) for r in ks_256) / max(1, len(ks_256)),
        "ks_dec_us":   sum(float(r["dec_us"]) for r in ks_128) / max(1, len(ks_128)),
        "ks_lesion_psnr": float(les_k["lesion_psnr_db"]) if les_k else 0.0,
        "ks_lesion_rec":  float(les_k["lesion_rec_pct"]) if les_k else 0.0,
        "b3_avg_psnr": sum(float(r["mag_psnr_db"]) for r in b3) / max(1, len(b3)),
        "b3_gain_zfp": sum(float(r["gain_db"]) for r in b3) / max(1, len(b3)),
        "b3_avg_ssim": sum(float(r["ssim"]) for r in b3) / max(1, len(b3)),
        "b3_iop_ge_psnr": sum(float(r["mag_psnr_db"]) for r in iop_rows) / max(1, len(iop_rows)),
        "b3_dec_us":   sum(float(r["dec_us"]) for r in b3) / max(1, len(b3)),
        "b3_wins_zfp": float(sum(1 for r in b3 if float(r["gain_db"]) > 0.0)),
        "b3_cells":    float(len(b3)),
        "b3_lesion_psnr": float(les_3["lesion_psnr_db"]) if les_3 else 0.0,
        "b3_lesion_rec":  float(les_3["lesion_rec_pct"]) if les_3 else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "python" / "mri_experiments.json")
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--python", type=str, default=sys.executable)
    args = ap.parse_args()

    subprocess.run(["cmake", "-B", "build"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["cmake", "--build", "build", "-j2", "--target", "nn_kernels_shared", "bench_mri_variant"], cwd=ROOT, check=True)

    if not DATASET.exists():
        subprocess.run([args.python, "-u", "python/prepare_and_train_medical_mri.py", "--skip-2d-train", "--skip-3d-train"], cwd=ROOT, check=True)

    exps = json.loads(args.config.read_text(encoding="utf-8"))["experiments"]
    if args.only:
        wanted = set(args.only.split(","))
        exps = [e for e in exps if e["label"] in wanted]

    exp_dir = ROOT / "experiments" / f"mri_paradigms_{datetime.now():%Y%m%d_%H%M%S}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    md_path = exp_dir / "experiment_results.md"
    csv_path = exp_dir / "summary.csv"

    md_path.write_text(
        "# Medical MRI — 6 Training Paradigms Comparison (Held-Out Stanford Multi-Patient k-Space + IXI 4-Cohort 3D Brain)\n\n"
        "| # | Paradigm | Train (s) | kSpace PSNR (128/256) | Δ vs IFFT | kSpace SSIM | 8x Lesion PSNR (Rec%) | "
        "3D Brain PSNR (12 cells) | Δ vs ZFP | GE Cross-Vendor PSNR | 64x Aneurysm PSNR (Rec%) | Wins vs ZFP |\n"
        "|:-:|----------|--:|--:|--:|--:|--:|--:|--:|--:|--:|:-:|\n",
        encoding="utf-8",
    )

    models_exp = ROOT / "models" / "experiments"
    models_exp.mkdir(parents=True, exist_ok=True)

    for idx, e in enumerate(exps, 1):
        lbl = e["label"]
        w2 = models_exp / f"{lbl}_kspace_v7.bin"
        w3 = models_exp / f"{lbl}_brain3d_v6.bin"
        print(f"[{datetime.now():%H:%M:%S}] ({idx}/{len(exps)}) Running {lbl} ...", flush=True)

        t0 = time.perf_counter()
        with open(exp_dir / f"{lbl}_train.log", "w", encoding="utf-8") as lf:
            tr = subprocess.run(
                [args.python, "-u", "python/train_mri_paradigms.py",
                 "--config-json", str(args.config), "--label", lbl,
                 "--out-2d", str(w2), "--out-3d", str(w3)],
                cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, text=True,
            )
        dt = time.perf_counter() - t0
        if tr.returncode != 0:
            print(f"  [!] Train failed for {lbl}; see {lbl}_train.log", flush=True)
            continue

        ev_csv = exp_dir / f"{lbl}_eval.csv"
        with open(exp_dir / f"{lbl}_eval.log", "w", encoding="utf-8") as lf:
            ev = subprocess.run(
                [str(BENCH), "--dataset", str(DATASET), "--weights-2d", str(w2), "--weights-3d", str(w3),
                 "--label", lbl, "--csv", str(ev_csv)],
                cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, text=True,
            )
        if ev.returncode != 0:
            print(f"  [!] Eval failed for {lbl}; see {lbl}_eval.log", flush=True)
            continue

        s = summarize(read_csv(ev_csv))
        write_hdr = not csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            keys = sorted(s.keys())
            if write_hdr:
                w.writerow(["label", "train_s"] + keys)
            w.writerow([lbl, f"{dt:.1f}"] + [f"{s[k]:.4f}" for k in keys])

        with open(md_path, "a", encoding="utf-8") as f:
            f.write(
                f"| {idx} | `{lbl}` | {dt:.0f} | **{s['ks_avg_psnr']:.2f}** ({s['ks_128_psnr']:.2f}/{s['ks_256_psnr']:.2f}) "
                f"| {s['ks_avg_gain']:+.2f} | {s['ks_avg_ssim']:.4f} | {s['ks_lesion_psnr']:.2f} ({s['ks_lesion_rec']:.1f}%) "
                f"| **{s['b3_avg_psnr']:.2f}** | {s['b3_gain_zfp']:+.2f} | {s['b3_iop_ge_psnr']:.2f} "
                f"| {s['b3_lesion_psnr']:.2f} ({s['b3_lesion_rec']:.1f}%) | {int(s['b3_wins_zfp'])}/{int(s['b3_cells'])} |\n"
            )
        print(
            f"  -> kSpace={s['ks_avg_psnr']:.2f} dB ({s['ks_avg_gain']:+.2f} vs IFFT, Lesion={s['ks_lesion_psnr']:.2f} dB / {s['ks_lesion_rec']:.1f}%) | "
            f"3DBrain={s['b3_avg_psnr']:.2f} dB ({s['b3_gain_zfp']:+.2f} vs ZFP, GE={s['b3_iop_ge_psnr']:.2f} dB, Wins={int(s['b3_wins_zfp'])}/{int(s['b3_cells'])})",
            flush=True,
        )

    print(f"\n[DONE] Summary Markdown: {md_path}\n[DONE] Summary CSV     : {csv_path}")


if __name__ == "__main__":
    main()
