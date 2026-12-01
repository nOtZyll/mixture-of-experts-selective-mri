"""§7.2, §13.3 Prediksi seluruh metode, 15 pola, dari feature cache, untuk kelima outer fold.

  --set inner  prediksi out-of-fold inner CV: model cv0..cv4 tiap outer fold pada inner fold eval-nya. Dasar
               pemilihan nilai operasional aturan keputusan dan diagnostik adaptivitas (per outer fold).
  --set test   model refit (run final) tiap outer fold pada pasien ujinya; gabungan = seluruh pasien, masing-masing
               tepat sekali (hasil utama). Membutuhkan konfigurasi terpilih dan nilai operasional SETIAP outer fold
               yang SUDAH ada, sehingga tidak ada pemilihan yang dapat dipengaruhi pasien uji.
  --set final_inner  prediksi out-of-fold 5-fold CV seluruh data (run cv0..cv4 final model, kunci 'full'); dasar
               pemilihan nilai operasional final model. Final model sendiri tidak punya pasien uji.
  --set sep_inner  test set terpisah: prediksi out-of-fold 5-fold CV pada 396 pasien (run cv0..cv4, kunci 'sep').
  --set sep_refit  test set terpisah: model refit 396 pasien (jumlah epoch tetap) pada 99 pasien test. Membutuhkan
           nilai operasional 'sep' yang sudah ada.

Output: outputs/predictions/{backbone}/{set}/{method}.parquet, satu baris per pasien per pola:
  outer, pid, run, pattern, y, prob1, w_T1..w_FLAIR, S_T1..S_FLAIR, rule, value
Metode:
  proposed                 konfigurasi terpilih outer fold itu; rule 'none' (= Pre-Execution Gating, p = 1.0);
                           set test juga memuat top_p / top_k / threshold pada nilai operasional outer fold itu
  proposed_entropy/_curriculum   rule 'none' (ablasi RQ1)
  {proposed*}_sweep        seluruh grid ketiga aturan
  concat_fusion, post_expert_gating, static_weight_gating   rule 'none'
  single_modality          hanya pola yang memuat T1c
  experts                  prob tiap expert Tahap 2 pada modalitasnya sendiri (RQ2, §13.4)

Jalankan:  python -m src.eval.predict --backbone dinov2_vitb14 --set inner
           python -m src.eval.predict --backbone dinov2_vitb14 --set test
           python -m src.eval.predict --backbone dinov2_vitb14 --set final_inner
"""
import argparse
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from src import paths
from src.common import PATTERNS, get_device, load_json, pattern_str, pattern_tensor
from src.config import BACKBONES, CFG, CV_RUNS, FINAL_RUN, FULL, MAIN_BACKBONE, MODALITIES, OUTER_FOLDS, SEP, T1C
from src.data.datasets import FeatureBank
from src.data.splits import get_run, load_splits
from src.eval.operating_point import assert_rule_equivalence, pattern_state, rule_output
from src.inference.decision_rules import RULES, grid
from src.models.checkpoints import load_experts, load_method, selected_config
from src.models.methods import PROPOSED_CONFIGS

BASELINES = ("concat_fusion", "post_expert_gating", "static_weight_gating")


def require_operating_points(backbone: str, outer: int) -> dict:
    path = paths.operating_points_json(backbone, outer)
    if not path.exists():
        raise SystemExit(f"{path} belum ada. Nilai operasional dipilih dari prediksi inner CV "
                         "(src.eval.operating_point) SEBELUM pasien uji outer fold dievaluasi.")
    return load_json(path)


def require_test_allowed(backbone: str) -> None:
    allowed = {MAIN_BACKBONE, *CFG["sensitivity"]}
    if backbone not in allowed:
        raise SystemExit(f"{backbone} bukan backbone utama atau sensitivity ({sorted(allowed)}).")


def outer_value(outer):
    """Isi kolom 'outer': bilangan untuk outer fold, 'full' untuk final model, 'sep' untuk test set terpisah."""
    return outer if outer in (FULL, SEP) else int(outer)


def frame(outer, pids, run, pat, y, out, rule="none", value=np.nan) -> pd.DataFrame:
    n = len(pids)
    prob1 = out["prob"][:, 1].float().cpu().numpy()
    w = out["w"].float().cpu().numpy() if out["w"] is not None else np.full((n, len(MODALITIES)), np.nan)
    S = out["S"].cpu().numpy().astype(bool)
    cols = {"outer": outer_value(outer), "pid": list(pids), "run": run, "pattern": pattern_str(pat), "y": y, "prob1": prob1}
    cols.update({f"w_{m}": w[:, i] for i, m in enumerate(MODALITIES)})
    cols.update({f"S_{m}": S[:, i] for i, m in enumerate(MODALITIES)})
    cols.update({"rule": rule, "value": float(value)})
    return pd.DataFrame(cols)


@torch.no_grad()
def predict_run(bank, splits, backbone, outer, run, frames, chosen=None):
    r = get_run(splits, outer, run)
    ev = bank.index(r["eval"])
    pids = r["eval"]
    h, center, y = bank.h()[ev], bank.center[ev], bank.y[ev].cpu().numpy()
    n = len(pids)
    F = lambda pat, out, rule="none", value=np.nan: frame(outer, pids, run, pat, y, out, rule, value)  # noqa: E731

    experts = load_experts(backbone, outer, run, bank.device)
    ex = {"outer": outer_value(outer), "pid": list(pids), "run": run, "y": y}
    for i, m in enumerate(MODALITIES):
        ex[f"prob1_{m}"] = torch.softmax(experts[i](h[:, i])[1].float(), -1)[:, 1].cpu().numpy()
    frames["experts"].append(pd.DataFrame(ex))

    for name in BASELINES:
        method, _ = load_method(backbone, name, outer, run, bank.device)
        for pat in PATTERNS:
            frames[name].append(F(pat, method.predict(h, center, pattern_tensor(pat, n, h.device))))

    method, _ = load_method(backbone, "single_modality", outer, run, bank.device)
    for pat in PATTERNS:
        if pat[T1C]:
            frames["single_modality"].append(F(pat, method.predict(h, center, pattern_tensor(pat, n, h.device))))

    sel = selected_config(backbone, outer)
    for cfg in PROPOSED_CONFIGS:
        method, _ = load_method(backbone, cfg, outer, run, bank.device)
        assert_rule_equivalence(method, h, center)           # §12.2, di awal setiap evaluasi
        targets = [cfg] + (["proposed"] if cfg == sel else [])
        for pat in PATTERNS:
            c, w, u = pattern_state(method, h, center, pat)
            dense = F(pat, rule_output(method, c, w, u))
            for t in targets:
                frames[t].append(dense)
            for rule in RULES:
                for v in grid(rule):
                    fr = F(pat, rule_output(method, c, w, u, rule, v), rule, v)
                    for t in targets:
                        frames[f"{t}_sweep"].append(fr)
                if chosen is not None and cfg == sel:
                    frames["proposed"].append(F(pat, rule_output(method, c, w, u, rule, chosen[rule]), rule, chosen[rule]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--set", required=True, choices=paths.PRED_SETS, dest="split_set")
    args = ap.parse_args(argv)

    if args.split_set == "test":
        require_test_allowed(args.backbone)
        chosen = {o: require_operating_points(args.backbone, o)["chosen"] for o in OUTER_FOLDS}
        jobs = [(o, FINAL_RUN) for o in OUTER_FOLDS]
    elif args.split_set == "final_inner":
        chosen = {FULL: None}
        jobs = [(FULL, run) for run in CV_RUNS]
    elif args.split_set == "sep_inner":
        chosen = {SEP: None}
        jobs = [(SEP, run) for run in CV_RUNS]
    elif args.split_set == "sep_refit":
        require_test_allowed(args.backbone)
        chosen = {SEP: require_operating_points(args.backbone, SEP)["chosen"]}
        jobs = [(SEP, FINAL_RUN)]
    elif args.split_set == "inner":
        chosen = {o: None for o in OUTER_FOLDS}
        jobs = [(o, run) for o in OUTER_FOLDS for run in CV_RUNS]
    else:
        raise SystemExit(f"set {args.split_set} dibuat oleh src.eval.holdout_check atau src.eval.separate_test")

    bank = FeatureBank(args.backbone, get_device())
    splits = load_splits()
    frames = defaultdict(list)
    for o, run in jobs:
        print(f"  outer{o} {run}")
        predict_run(bank, splits, args.backbone, o, run, frames, chosen[o])
    for name, parts in frames.items():
        out = paths.predictions_file(args.backbone, args.split_set, name)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    print(f"{len(frames)} berkas prediksi tersimpan di {paths.predictions_dir(args.backbone, args.split_set)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
