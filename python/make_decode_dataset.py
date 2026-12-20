#!/usr/bin/env python3
"""Build the fixed held-out DECODE-EVAL dataset used by every decode experiment.

Source (official SDRBench Hurricane-ISABEL, never used for training):
  TCf48, QVAPORf48, CLOUDf48  -> 256 deterministic stratified 16x16x16 blocks each (seed 20261220).

Output: datasets/decode_eval/decode_eval_v1.bin  (read by benchmarks/07_decode_variants/bench_decode_variant.cpp)
  header  : u32 magic 'DEVL', u32 version=1, u32 n_fields
  per field: char[16] name, u32 n_blocks, f32 global_range
  payload : per field, float32[n_blocks * 4096] ground-truth blocks (z, y, x order)
and decode_eval_v1.json (sha256 + meta) for reproducibility.
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from prepare_and_train_sdrbench import extract_clean_16x3_blocks, load_isabel_field

HELD_OUT = [("TCf48", "TCf48.bin.f32"), ("QVAPORf48", "QVAPORf48.bin.f32"), ("CLOUDf48", "CLOUDf48.bin.f32")]
MAGIC = 0x4C564544  # "DEVL"


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=root / "datasets" / "sdrbench_isabel")
    p.add_argument("--out-dir", type=Path, default=root / "datasets" / "decode_eval")
    p.add_argument("--blocks-per-field", type=int, default=256)
    p.add_argument("--seed", type=int, default=20261220)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    payload, meta_fields = [], []
    for name, fname in HELD_OUT:
        vol, rng_val = load_isabel_field(args.data_dir / fname)
        blocks = extract_clean_16x3_blocks(vol, rng_val, args.blocks_per_field, rng, stratified=True)
        del vol
        blocks = np.ascontiguousarray(blocks.astype("<f4"))
        payload.append((name, rng_val, blocks))
        meta_fields.append({"name": name, "blocks": int(blocks.shape[0]), "global_range": rng_val})
        print(f"[decode-eval] {name}: {blocks.shape[0]} blocks, range={rng_val:.4e}")

    out_bin = args.out_dir / "decode_eval_v1.bin"
    with open(out_bin, "wb") as f:
        f.write(struct.pack("<III", MAGIC, 1, len(payload)))
        for name, rng_val, blocks in payload:
            f.write(name.encode("ascii").ljust(16, b"\0"))
            f.write(struct.pack("<If", blocks.shape[0], rng_val))
        for _, _, blocks in payload:
            f.write(blocks.tobytes())

    digest = hashlib.sha256(out_bin.read_bytes()).hexdigest()
    (args.out_dir / "decode_eval_v1.json").write_text(
        json.dumps({"file": out_bin.name, "sha256": digest, "seed": args.seed, "fields": meta_fields}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[decode-eval] wrote {out_bin} ({out_bin.stat().st_size} B) sha256={digest[:16]}...")


if __name__ == "__main__":
    main()
