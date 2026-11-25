"""§14 FLOPs per pasien dengan torch.utils.flop_counter.FlopCounterMode, pelengkap wall-clock time.

Dihitung pada jalur end-to-end yang sama (backbone benar-benar dijalankan untuk expert terpilih),
batch 1, rata-rata atas pasien uji outer fold cost.image_outer (model cost.outer, default final model).

Output: outputs/results/{backbone}/cost_flops.csv
Jalankan:  python -m src.cost.flops --backbone dinov2_vitb14 [--patterns full|all]
"""
import argparse
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from src import paths
from src.common import FULL_PATTERN, PATTERNS, get_device, pattern_str, pattern_tensor
from src.config import BACKBONES, T1C
from src.cost.common import cost_configs, load_cost_backbones, load_cost_method, load_test_images
from src.inference.end_to_end import EndToEnd
from src.models.methods import Proposed


def count_flops(fn, *args) -> int:
    with FlopCounterMode(display=False) as fc:
        fn(*args)
    return fc.get_total_flops()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--patterns", choices=["full", "all"], default="all")
    args = ap.parse_args(argv)

    device = get_device()
    backbones = load_cost_backbones(args.backbone, device)
    pids, x, center = load_test_images()
    N = len(pids)
    pats = [FULL_PATTERN] if args.patterns == "full" else [FULL_PATTERN] + [p for p in PATTERNS if p != FULL_PATTERN]

    # FLOPs backbone untuk satu modalitas (K = 28 anchor) -- sama untuk setiap expert
    one_mod = count_flops(lambda t: backbones[0](t.to(device).float()), x[0, 0])

    rows = []
    for cfg in cost_configs(args.backbone):
        method = load_cost_method(args.backbone, cfg["method"], device)
        pipe = EndToEnd(backbones, method, cfg["rule"], cfg["value"], device)
        for pat in pats:
            if cfg["label"] == "single_modality" and not pat[T1C]:
                continue
            c_all = pattern_tensor(pat, N, "cpu")
            per_patient, n_exp, router = [], [], []
            for i in range(N):
                args_i = (x[i: i + 1], center[i: i + 1], c_all[i: i + 1])
                per_patient.append(count_flops(pipe, *args_i))
                n_exp.append(pipe(*args_i)[1].sum().item())
                if isinstance(method, Proposed):
                    router.append(count_flops(pipe.route, args_i[0], args_i[2]))
            rows.append({"label": cfg["label"], "pattern": pattern_str(pat), "n_available": int(sum(pat)),
                         "n_patients": N,
                         "mean_experts": float(np.mean(n_exp)),
                         "gflops_per_patient_mean": np.mean(per_patient) / 1e9,
                         "gflops_per_patient_median": np.median(per_patient) / 1e9,
                         "router_gflops": np.mean(router) / 1e9 if router else np.nan,
                         "backbone_gflops_one_modality": one_mod / 1e9})
            print(f"{cfg['label']:<22} {pattern_str(pat)}  E|S| {rows[-1]['mean_experts']:.2f}  "
                  f"{rows[-1]['gflops_per_patient_mean']:.1f} GFLOPs/pasien")

    out = pd.DataFrame(rows)
    path = paths.results_dir(args.backbone) / "cost_flops.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"tersimpan: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
