"""Final model: prosedur pemilihan yang SAMA dengan setiap outer fold, dijalankan pada seluruh pasien (kunci 'full').

Nested CV menilai prosedurnya (lima kali, setiap pasien diuji tepat sekali). Final model adalah hasil prosedur itu
pada seluruh data, sehingga perkiraan performanya = hasil nested CV (tidak ada pasien uji terpisah):
  1. Tahap 2     kurva 5-fold CV seluruh pasien -> epoch tiap modalitas; expert cv0..cv4 dan final (seluruh pasien);
                 gerbang matriks spesialisasi dari prediksi out-of-fold
  2. target      logit cross-fit untuk loss kegunaan (§9.4), setiap run
  3. TPE         3 konfigurasi x 40 trial pada 5-fold CV seluruh pasien (hyperparameter + epoch)
  4. Tahap 3     metode yang di-tuning, pemilihan konfigurasi (entropy / curriculum), concat dan static
  5. aturan      prediksi out-of-fold 5-fold CV (set final_inner) -> nilai operasional Top-p, Top-k, threshold
  6. ringkasan   konfigurasi final model dan kestabilannya dibandingkan kelima outer fold
Hyperparameter kelima outer fold TIDAK dipakai langsung; mereka hanya hasil sampingan pengujian prosedur.

Output: outputs/checkpoints/{backbone}/full/..., outputs/tuning/{backbone}/full/, outputs/selection/{backbone}/full.json,
        outputs/operating_points/{backbone}/full.json, outputs/results/{backbone}/final_model/final_model.json,
        outputs/results/{backbone}/final_model/stability.csv
Jalankan:  python -m src.train.final_model --backbone dinov2_vitb14 [--steps stage2 usefulness tpe stage3 rules summary]
"""
import argparse
import sys

import pandas as pd

from src import paths
from src.common import get_device, load_json, now, save_json
from src.config import ALL_RUNS, BACKBONES, CFG, FULL, MODALITIES, OUTER_FOLDS
from src.data.datasets import FeatureBank
from src.data.splits import load_splits, require_final_splits
from src.models.methods import TUNED_METHODS, UNTUNED_METHODS

STEPS = ("stage2", "usefulness", "tpe", "stage3", "rules", "summary")


def step_stage2(bank, splits, backbone):
    from src.train import stage2_experts as s2
    return s2.run_outer(bank, splits, backbone, FULL)


def step_usefulness(bank, splits, backbone):
    from src.train.usefulness_targets import build
    for run in ALL_RUNS:
        build(bank, splits, backbone, FULL, run)


def step_tpe(bank, splits, backbone, n_trials=CFG["tuning"]["n_trials"]):
    import optuna

    from src.train.stage2_experts import require_specialization
    from src.tune.tpe_search import run_search
    require_specialization(backbone, FULL)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for config in CFG["tuning"]["configs"]:
        print(f"\n== {backbone} / final model / {config} ==")
        run_search(bank, splits, backbone, FULL, config, n_trials)


def step_stage3(bank, splits, backbone):
    from src.train import stage3_routing as s3
    for name in TUNED_METHODS:
        s3.run_method(bank, splits, backbone, FULL, name)
    s3.select_config(backbone, FULL)
    for name in UNTUNED_METHODS:
        s3.run_method(bank, splits, backbone, FULL, name)


def step_rules(backbone):
    from src.eval import predict
    from src.eval.operating_point import choose_outer
    predict.main(["--backbone", backbone, "--set", "final_inner"])
    return choose_outer(backbone, FULL)


def settings(backbone: str, outer) -> dict:
    """Konfigurasi hasil prosedur pemilihan di satu outer fold (atau final model)."""
    sel = load_json(paths.selection_json(backbone, outer))
    s2 = load_json(paths.stage2_epochs_json(backbone, outer))["modalities"]
    op = load_json(paths.operating_points_json(backbone, outer))
    tuned = {n: load_json(paths.tuning_json(backbone, outer, n)) for n in TUNED_METHODS}
    untuned = {n: load_json(paths.stage3_epochs_json(backbone, outer, n)) for n in UNTUNED_METHODS}
    spec = load_json(paths.specialization_json(backbone, outer))
    return {"selected": sel["selected"], "L_cv": sel["L_cv"],
            "stage2_epochs": {m: int(s2[m]["epochs"]) for m in MODALITIES},
            "hp": {n: tuned[n]["best_params"] for n in TUNED_METHODS},
            "epochs": {**{n: int(tuned[n]["best_epochs"]) for n in TUNED_METHODS},
                       **{n: int(untuned[n]["epochs"]) for n in UNTUNED_METHODS}},
            "operating_points": op["chosen"], "reference_auc_cv": op["reference_auc"],
            "router_adaptivity": {k: op["router_adaptivity"][k] for k in
                                  ("sd_within", "frac_switch", "spearman_heldout", "auc_top1_full",
                                   "fixed_modality", "auc_fixed", "diff_top1_fixed", "diff_top1_fixed_ci")},
            "specialization_passed": spec["passed"], "specialization_diag_mean": spec["diag_mean"]}


def stability_table(backbone: str) -> pd.DataFrame:
    """Satu baris per outer fold dan satu untuk final model: konfigurasi, hyperparameter utama, epoch, aturan."""
    rows = []
    for o in (*OUTER_FOLDS, FULL):
        s = settings(backbone, o)
        sel = s["selected"]
        hp = s["hp"][sel]
        row = {"model": "final model" if o == FULL else f"outer {o}", "konfigurasi": sel,
               "L_cv entropy": s["L_cv"]["proposed_entropy"], "L_cv curriculum": s["L_cv"]["proposed_curriculum"],
               **{f"epoch Tahap 2 {m}": s["stage2_epochs"][m] for m in MODALITIES},
               "epoch Tahap 3": s["epochs"][sel], "lr_router": hp["lr_router"], "lr_head": hp["lr_head"],
               "lambda_use": hp.get("lambda_use"), "beta": hp.get("beta", 0.0),
               **{f"nilai {r}": v for r, v in s["operating_points"].items()},
               "SD bobot router": s["router_adaptivity"]["sd_within"]}
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def step_summary(backbone: str) -> dict:
    s = settings(backbone, FULL)
    out = {"created": now(), "backbone": backbone, "model": "final model (seluruh pasien)",
           "n_patients": len(load_splits()["full"]["dev"]),
           "checkpoints": {n: paths.rel(paths.stage3_ckpt(backbone, FULL, n, "final"))
                           for n in (*TUNED_METHODS, *UNTUNED_METHODS)},
           "stage2_checkpoint": paths.rel(paths.stage2_ckpt(backbone, FULL, "final")),
           "performance_estimate": "nested CV 495 pasien (outputs/results/{backbone}/test), bukan dari final model",
           **s}
    save_json(out, paths.final_model_json(backbone))
    tab = stability_table(backbone)
    tab.to_csv(paths.final_model_json(backbone).parent / "stability.csv")
    print(f"final model {backbone}: konfigurasi {s['selected']} ({', '.join(f'{k} {v:.4f}' for k, v in s['L_cv'].items())}), "
          f"nilai operasional {s['operating_points']}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--steps", nargs="+", default=list(STEPS), choices=STEPS)
    ap.add_argument("--n-trials", type=int, default=CFG["tuning"]["n_trials"])
    args = ap.parse_args(argv)

    splits = load_splits()
    require_final_splits(splits)
    bank = FeatureBank(args.backbone, get_device()) if set(args.steps) - {"rules", "summary"} else None
    for step in args.steps:
        print(f"\n### final model: {step}")
        if step == "stage2":
            if not step_stage2(bank, splits, args.backbone)["passed"]:
                return 1
        elif step == "usefulness":
            step_usefulness(bank, splits, args.backbone)
        elif step == "tpe":
            step_tpe(bank, splits, args.backbone, args.n_trials)
        elif step == "stage3":
            step_stage3(bank, splits, args.backbone)
        elif step == "rules":
            step_rules(args.backbone)
        else:
            step_summary(args.backbone)
    return 0


if __name__ == "__main__":
    sys.exit(main())
