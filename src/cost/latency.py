"""§14 Latency wall-clock, throughput, overhead router.

Batas: citra 2.5D sudah di RAM (CPU) -> ... -> probabilitas kembali ke CPU, torch.cuda.synchronize().
Model cost.outer (default final model); citra pasien uji outer fold cost.image_outer; bf16 autocast untuk seluruh metode.

  latency batch 1   satu pasien per iterasi; 20 iterasi warmup dibuang, 100 diukur; median dan IQR
  latency batched   batch 16 pasien, iterasi sama
  throughput        N / T untuk seluruh pasien uji (batch 1 dan batch 16)
  overhead router   router saja (pindah anchor router + router), cara yang sama

Dengan --patterns all, latency batch 1, throughput batch 1, dan overhead router diukur di ke-15 pola; latency dan
throughput batch 16 hanya di kondisi lengkap kecuali --batched all (batch 16 paling lama diukur).

Dengan --outer 0..4 diukur model outer fold itu pada pasien ujinya sendiri (biaya nested CV, src/cost/common.py).
Dengan --outer sep diukur final model (refit 396 pasien) pada 99 pasien test set terpisah.

Output: outputs/results/{backbone}/cost_latency.csv (final model)
        outputs/results/{backbone}/cost_outer/cost_latency_outer{o}.csv (--outer o)
Jalankan:  python -m src.cost.latency --backbone dinov2_vitb14 [--patterns full|all] [--batched full|all] [--outer o]
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
import torch

from src import paths
from src.common import FULL_PATTERN, PATTERNS, get_device, pattern_str, pattern_tensor
from src.config import BACKBONES, T1C
from src.cost.common import (CCFG, cost_configs, cost_csv, load_cost_backbones, load_cost_method,
                              load_test_images, resolve)
from src.inference.end_to_end import EndToEnd
from src.models.methods import Proposed


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def time_calls(fn, batches, warmup, iters, device) -> np.ndarray:
    """Waktu (ms) tiap panggilan; batches dipakai bergiliran."""
    times = []
    for it in range(warmup + iters):
        args = batches[it % len(batches)]
        _sync(device)
        t0 = time.perf_counter()
        fn(*args)
        _sync(device)
        if it >= warmup:
            times.append((time.perf_counter() - t0) * 1e3)
    return np.array(times)


def make_batches(x, center, c_pat, bs):
    N = x.shape[0]
    return [(x[i: i + bs], center[i: i + bs], c_pat[i: i + bs]) for i in range(0, N, bs)]


def stats(prefix, t):
    q1, med, q3 = np.percentile(t, [25, 50, 75])
    return {f"{prefix}_median_ms": med, f"{prefix}_q1_ms": q1, f"{prefix}_q3_ms": q3, f"{prefix}_iqr_ms": q3 - q1}


def throughput(pipe, batches, device) -> float:
    n = sum(b[0].shape[0] for b in batches)
    _sync(device)
    t0 = time.perf_counter()
    for b in batches:
        pipe(*b)
    _sync(device)
    return n / (time.perf_counter() - t0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--patterns", choices=["full", "all"], default="all")
    ap.add_argument("--outer", default=None, help="model yang diukur: full, sep, atau 0..4 (default cost.outer)")
    ap.add_argument("--image-outer", default=None,
                    help="pasien uji outer fold sebagai input (default: = --outer bila 0..4, selain itu cost.image_outer)")
    ap.add_argument("--batched", choices=["full", "all"], default="full",
                    help="pola yang diukur dengan batch 16 (default hanya kondisi lengkap)")
    ap.add_argument("--warmup", type=int, default=CCFG["warmup"])
    ap.add_argument("--iters", type=int, default=CCFG["iters"])
    ap.add_argument("--batch-size", type=int, default=CCFG["batch_size"])
    args = ap.parse_args(argv)

    device = get_device()
    torch.backends.cudnn.benchmark = False
    backbones = load_cost_backbones(args.backbone, device)
    outer, image_outer = resolve(args.outer, args.image_outer)
    pids, x, center = load_test_images(image_outer)
    N = len(pids)
    pats = [FULL_PATTERN] if args.patterns == "full" else [FULL_PATTERN] + [p for p in PATTERNS if p != FULL_PATTERN]
    print(f"model {outer}, citra {N} pasien uji ({image_outer}), {len(pats)} pola, perangkat {torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu'}")

    rows = []
    for cfg in cost_configs(args.backbone, outer):
        method = load_cost_method(args.backbone, cfg["method"], device, outer)
        pipe = EndToEnd(backbones, method, cfg["rule"], cfg["value"], device)
        for pat in pats:
            if cfg["label"] == "single_modality" and not pat[T1C]:
                continue
            c_all = pattern_tensor(pat, N, "cpu")
            b1 = make_batches(x, center, c_all, 1)
            bb = make_batches(x, center, c_all, args.batch_size)
            n_exp = sum(pipe(*b)[1].sum().item() for b in bb) / N      # rata-rata per pasien
            row = {"label": cfg["label"], "method": cfg["method"], "rule": cfg["rule"], "value": cfg["value"],
                   "pattern": pattern_str(pat), "n_available": int(sum(pat)), "n_patients": N, "mean_experts": n_exp}
            row.update(stats("batch1", time_calls(pipe, b1, args.warmup, args.iters, device)))
            row["throughput_batch1_per_s"] = throughput(pipe, b1, device)
            if args.batched == "all" or pat == FULL_PATTERN:
                row.update(stats(f"batch{args.batch_size}", time_calls(pipe, bb, args.warmup, args.iters, device)))
                row[f"throughput_batch{args.batch_size}_per_s"] = throughput(pipe, bb, device)
            if isinstance(method, Proposed):
                route = lambda xb, cb, ccb: pipe.route(xb, ccb).cpu()      # noqa: E731
                row.update(stats("router_batch1", time_calls(route, b1, args.warmup, args.iters, device)))
            rows.append(row)
            bs_ms = row.get(f"batch{args.batch_size}_median_ms")
            print(f"{cfg['label']:<22} {pattern_str(pat)}  E|S| {n_exp:.2f}  batch1 {row['batch1_median_ms']:.2f} ms"
                  + (f"  batch{args.batch_size} {bs_ms:.1f} ms" if bs_ms is not None else ""))

    out = pd.DataFrame(rows)
    out.insert(0, "outer", str(outer))
    out.insert(1, "image_outer", image_outer)
    path = cost_csv(args.backbone, "latency", outer)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"tersimpan: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
