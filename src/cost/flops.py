"""§14 FLOPs per pasien dengan torch.utils.flop_counter.FlopCounterMode, pelengkap wall-clock time.

Dihitung pada jalur end-to-end yang sama (backbone benar-benar dijalankan untuk expert terpilih),
batch 1, rata-rata atas pasien uji outer fold cost.image_outer (model cost.outer, default final model).

Dengan --outer 0..4 dihitung model outer fold itu pada pasien ujinya sendiri (biaya nested CV).
Dengan --outer sep dihitung final model (refit 396 pasien) pada 99 pasien test set terpisah.

Output: outputs/results/{backbone}/cost_flops.csv (final model)
        outputs/results/{backbone}/cost_outer/cost_flops_outer{o}.csv (--outer o)
Jalankan:  python -m src.cost.flops --backbone dinov2_vitb14 [--patterns full|all] [--outer o]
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
from src.cost.common import cost_configs, cost_csv, load_cost_backbones, load_cost_method, load_test_images, resolve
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
    ap.add_argument("--outer", default=None, help="model yang diukur: full, sep, atau 0..4 (default cost.outer)")
    ap.add_argument("--image-outer", default=None,
                    help="pasien uji outer fold sebagai input (default: = --outer bila 0..4, selain itu cost.image_outer)")
    args = ap.parse_args(argv)

    device = get_device()
    backbones = load_cost_backbones(args.backbone, device)
    outer, image_outer = resolve(args.outer, args.image_outer)
    pids, x, center = load_test_images(image_outer)
    N = len(pids)
    pats = [FULL_PATTERN] if args.patterns == "full" else [FULL_PATTERN] + [p for p in PATTERNS if p != FULL_PATTERN]

    # FLOPs backbone untuk satu modalitas (K = 28 anchor) -- sama untuk setiap expert
    one_mod = count_flops(lambda t: backbones[0](t.to(device).float()), x[0, 0])

    rows = []
    for cfg in cost_configs(args.backbone, outer):
        method = load_cost_method(args.backbone, cfg["method"], device, outer)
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
    out.insert(0, "outer", str(outer))
    out.insert(1, "image_outer", image_outer)
    path = cost_csv(args.backbone, "flops", outer)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"tersimpan: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
