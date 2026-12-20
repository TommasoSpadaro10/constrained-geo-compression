#!/usr/bin/env python3
"""Decode-performance experiment runner (modelled on the wine_quality_classification `run_experiments.py`).

Each experiment = one CNNW v6 configuration (steps, hidden channels, lr, epochs, loss weights, seed ...).
Pipeline per run:
    1. train      -> python/train_sdrbench_dct_v6.py  (train fields ONLY: Uf48, Vf48, QCLOUDf48)
    2. export     -> models/<label>.bin (+ C-AVX2 parity gate inside the trainer)
    3. evaluate   -> build/bench_decode_variant on datasets/decode_eval/decode_eval_v1.bin
                     (held-out TCf48/QVAPORf48/CLOUDf48 vs official LLNL ZFP + linear A^+y baseline)
    4. log        -> experiments/decode_run_<ts>/experiment_results.md + results.csv (+ sources snapshot)

Run it ON THE SERVER (see `remote.ps1 decode-exp`):
    python3 python/run_decode_experiments.py --config python/decode_experiments.json [--only label1,label2]
    python3 python/run_decode_experiments.py --resume experiments/decode_run_YYYYmmdd_HHMMSS

Network edits (depth/width/activation/new layers) go in python/constrained_unrolled_net.py::ADMMUnrolledNet3D;
the C++ CNNW v6 executor supports 3x3x3 Conv3D x3 per step with ReLU (see src/constrained_solver.cpp::eval_block).
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "decode_eval" / "decode_eval_v1.bin"
BENCH = ROOT / "build" / "bench_decode_variant"
SNAPSHOT_FILES = [
    "python/constrained_unrolled_net.py",
    "python/train_sdrbench_dct_v6.py",
    "src/constrained_solver.cpp",
    "include/constrained_solver.hpp",
    "src/neural_inference_kernels.c",
    "benchmarks/common/hypr_dct3d_codec.hpp",
]
FIELDS = ["TCf48", "QVAPORf48", "CLOUDf48"]
PROFILES = ["256B", "512B", "1024B"]


def run(cmd: List[str], log: Path) -> subprocess.CompletedProcess:
    with open(log, "w", encoding="utf-8") as f:
        return subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, text=True)


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize(rows: List[Dict[str, str]]) -> Dict[str, float]:
    cnn = {(r["field"], r["profile"]): r for r in rows if r["codec"] == "cnnw_v6"}
    lin = {(r["field"], r["profile"]): r for r in rows if r["codec"] == "linear_pinv"}
    zfp = {(r["field"], r["profile"]): r for r in rows if r["codec"] == "zfp"}
    keys = [(f, p) for f in FIELDS for p in PROFILES if (f, p) in cnn]
    out: Dict[str, float] = {}
    for f in FIELDS:
        for p in PROFILES:
            if (f, p) in cnn:
                out[f"psnr_{f}_{p}"] = float(cnn[(f, p)]["psnr_db"])
    out["avg_psnr"] = sum(float(cnn[k]["psnr_db"]) for k in keys) / max(1, len(keys))
    out["avg_gain_vs_linear"] = sum(float(cnn[k]["psnr_db"]) - float(lin[k]["psnr_db"]) for k in keys) / max(1, len(keys))
    out["avg_gain_vs_zfp"] = sum(float(cnn[k]["psnr_db"]) - float(zfp[k]["psnr_db"]) for k in keys) / max(1, len(keys))
    out["dec_us_mean"] = sum(float(cnn[k]["dec_us_mean"]) for k in keys) / max(1, len(keys))
    out["dec_us_p95"] = max(float(cnn[k]["dec_us_p95"]) for k in keys)
    out["weights_bytes"] = float(next(iter(cnn.values()))["weights_bytes"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "python" / "decode_experiments.json")
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--batch-threads", type=int, default=1, help="Base-station batch decode threads for the latency column")
    ap.add_argument("--python", type=str, default=sys.executable)
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()

    if not DATASET.exists():
        subprocess.run([args.python, "python/make_decode_dataset.py"], cwd=ROOT, check=True)
    if not args.skip_build:
        subprocess.run(["cmake", "-B", "build"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["cmake", "--build", "build", "-j2", "--target", "bench_decode_variant"], cwd=ROOT, check=True)

    experiments: List[dict] = json.loads(args.config.read_text(encoding="utf-8"))["experiments"]
    if args.only:
        wanted = set(args.only.split(","))
        experiments = [e for e in experiments if e["label"] in wanted]

    if args.resume:
        exp_dir = args.resume if args.resume.is_absolute() else ROOT / args.resume
    else:
        exp_dir = ROOT / "experiments" / f"decode_run_{datetime.now():%Y%m%d_%H%M%S}"
        exp_dir.mkdir(parents=True, exist_ok=True)
        snap = exp_dir / "sources"
        snap.mkdir(exist_ok=True)
        for rel in SNAPSHOT_FILES:
            if (ROOT / rel).exists():
                shutil.copy(ROOT / rel, snap / Path(rel).name)
        shutil.copy(args.config, exp_dir / "config.json")
    results_md = exp_dir / "experiment_results.md"
    results_csv = exp_dir / "results.csv"
    done = set()
    if results_csv.exists():
        done = {r["label"] for r in read_csv_rows(results_csv)}
    else:
        results_md.write_text(
            "# Decode experiments (CNNW v6 on HYPR-DCT3D, held-out SDRBench vs LLNL ZFP)\n\n"
            f"Start: {datetime.now():%Y-%m-%d %H:%M:%S}\n\n"
            "| Run | Label | Steps | H | Weights B | Epochs | Train s | PSNR TC 256B | PSNR QV 256B | PSNR CL 256B "
            "| Avg PSNR (9) | Gain vs linear | Gain vs ZFP | Dec us (mean) | Dec us (p95 max) |\n"
            "|:--:|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|\n",
            encoding="utf-8",
        )

    models_dir = ROOT / "models" / "experiments"
    models_dir.mkdir(parents=True, exist_ok=True)

    for idx, exp in enumerate(experiments, 1):
        label = exp["label"]
        if label in done:
            print(f"[skip] {label} already done")
            continue
        steps, hidden = int(exp.get("num_steps", 1)), int(exp.get("hidden_channels", 8))
        epochs = int(exp.get("epochs", 40))
        out_name = f"experiments/{label}.bin"
        print(f"[{datetime.now():%H:%M:%S}] ({idx}/{len(experiments)}) {label}: steps={steps} H={hidden} epochs={epochs}", flush=True)

        t0 = time.perf_counter()
        train_cmd = [
            args.python, "-u", "python/train_sdrbench_dct_v6.py",
            "--num-steps", str(steps), "--hidden-channels", str(hidden), "--epochs", str(epochs),
            "--lr", str(exp.get("lr", 3.5e-3)),
            "--weight-decay", str(exp.get("weight_decay", 1e-4)),
            "--seed", str(exp.get("seed", 20261219)),
            "--grad-loss-weight", str(exp.get("grad_loss_weight", 0.08)),
            "--batch-size", str(exp.get("batch_size", 32)),
            "--split-mode", str(exp.get("split_mode", "random")),
            "--front-cost-alpha", str(exp.get("front_cost_alpha", 0.0)),
            "--spectral-null-weight", str(exp.get("spectral_null_weight", 0.0)),
            "--ortho-lambda", str(exp.get("ortho_lambda", 0.0)),
            "--ncl-lambda", str(exp.get("ncl_lambda", 0.0)),
            "--natural-grad-blend", str(exp.get("natural_grad_blend", 0.0)),
            "--natural-grad-damping", str(exp.get("natural_grad_damping", 0.1)),
            "--scheduler", str(exp.get("scheduler", "cosine")),
            "--patience", str(exp.get("patience", 0)),
            "--out-name", out_name,
        ]
        tr = run(train_cmd, exp_dir / f"{label}_train.log")
        train_s = time.perf_counter() - t0
        if tr.returncode != 0:
            print(f"   [!] training failed, see {label}_train.log")
            with open(results_md, "a", encoding="utf-8") as f:
                f.write(f"| {idx} | {label} | {steps} | {hidden} | - | {epochs} | {train_s:.0f} | FAILED |||||||||\n")
            continue

        model_path = models_dir / f"{label}.bin"
        shutil.copy(model_path, exp_dir / f"{label}.bin")
        csv_out = exp_dir / f"{label}_eval.csv"
        ev = run([str(BENCH), "--dataset", str(DATASET), "--weights", str(model_path), "--label", label,
                  "--csv", str(csv_out), "--batch-threads", str(args.batch_threads)], exp_dir / f"{label}_eval.log")
        if ev.returncode != 0:
            print(f"   [!] evaluation failed, see {label}_eval.log")
            continue
        s = summarize(read_csv_rows(csv_out))

        append_header = not results_csv.exists()
        with open(results_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if append_header:
                w.writerow(["label", "num_steps", "hidden", "epochs", "train_s", "weights_bytes"] + sorted(s.keys()))
            w.writerow([label, steps, hidden, epochs, f"{train_s:.0f}", int(s["weights_bytes"])] + [f"{s[k]:.4f}" for k in sorted(s.keys())])
        with open(results_md, "a", encoding="utf-8") as f:
            f.write(
                f"| {idx} | {label} | {steps} | {hidden} | {int(s['weights_bytes'])} | {epochs} | {train_s:.0f} "
                f"| {s['psnr_TCf48_256B']:.2f} | {s['psnr_QVAPORf48_256B']:.2f} | {s['psnr_CLOUDf48_256B']:.2f} "
                f"| {s['avg_psnr']:.2f} | {s['avg_gain_vs_linear']:+.2f} | {s['avg_gain_vs_zfp']:+.2f} "
                f"| {s['dec_us_mean']:.1f} | {s['dec_us_p95']:.1f} |\n"
            )
        print(f"   -> avgPSNR={s['avg_psnr']:.2f} dB (gain vs linear {s['avg_gain_vs_linear']:+.2f}, vs ZFP {s['avg_gain_vs_zfp']:+.2f}) "
              f"dec={s['dec_us_mean']:.1f} us weights={int(s['weights_bytes'])} B", flush=True)

    with open(results_md, "a", encoding="utf-8") as f:
        f.write(f"\nEnd: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
    print(f"\nResults: {results_md}\nCSV    : {results_csv}")


if __name__ == "__main__":
    main()
