"""Pemeriksaan test set terpisah (arahan pembimbing, bimbingan 1 Desember 2026).

Berbeda dengan src.eval.holdout_check, di sini pasien test tidak pernah ikut pemilihan konfigurasi:
  split       kunci 'sep' di splits/folds.json: test = 99 pasien test holdout (sama dengan holdout_check),
              dev = train + val holdout (396 pasien), inner 5-fold stratified di dev
  stage2      prosedur Tahap 2 yang sama dengan outer fold (kurva 5-fold CV -> epoch, gerbang spesialisasi)
  usefulness  logit cross-fit untuk loss kegunaan, setiap run
  tpe         3 konfigurasi x 40 trial pada 5-fold CV dev (hyperparameter + epoch)
  stage3      metode yang di-tuning, pemilihan konfigurasi (entropy / curriculum), concat dan static
  rules       prediksi out-of-fold 5-fold CV (set sep_inner) -> nilai operasional Top-p, Top-k, threshold
  es          final model dengan EARLY STOPPING: expert dan model Tahap 3 dilatih di train holdout (316 pasien),
              berhenti berdasarkan validation loss pada val holdout (80 pasien). Hyperparameter, konfigurasi, dan
              nilai operasional dari langkah sebelumnya. Untuk setiap model: latih sampai max_epochs sambil
              merekam validation loss, tentukan epoch berhenti (src.train.epochs.early_stopping_epoch), lalu latih
              ulang dengan seed yang sama tepat sampai epoch itu (lintasan training identik)
  test        SATU kali di 99 pasien test: final model early stopping (set sep_test) dan, sebagai pembanding,
              model refit 396 pasien dengan jumlah epoch tetap dari CV (set sep_refit); performa + non-inferiority
  summary     tabel perbandingan dengan nested CV (495 pasien) dan holdout_check lama (test yang sama)

Output: splits/folds.json (kunci 'sep'; cadangan splits/folds_sebelum_sep.json)
        outputs/checkpoints/{backbone}/sep/...                  (prosedur pemilihan, seperti outer fold)
        outputs/checkpoints/{backbone}/sep/early_stopping/       stage2.pt, {metode}.pt, early_stopping.json
        outputs/predictions/{backbone}/sep_inner|sep_refit|sep_test/*.parquet
        outputs/results/{backbone}/sep_test/  dan  .../sep_refit/  performance_*.csv, bootstrap.csv
        outputs/results/{backbone}/sep_test/comparison.csv, summary.json
Jalankan:  python -m src.eval.separate_test --backbone dinov2_vitb14
           python -m src.eval.separate_test --backbone dinov2_vitb14 --steps es test summary   (lanjutan)
Biaya final model ini (Tabel 4.10 naskah):
           python -m src.cost.latency --backbone dinov2_vitb14 --outer sep
           python -m src.cost.flops --backbone dinov2_vitb14 --outer sep
"""
import argparse
import sys
from collections import defaultdict
from dataclasses import asdict

import pandas as pd
import torch

from src import paths
from src.common import get_device, load_json, now, save_json, set_seed
from src.config import ALL_RUNS, BACKBONES, CFG, MODALITIES, SEED, SEP
from src.data.datasets import FeatureBank
from src.data.splits import add_sep, load_splits
from src.losses.wce import class_weights
from src.models.checkpoints import selected_config
from src.models.expert import Expert, ExpertSet
from src.models.methods import PROPOSED_CONFIGS, TUNED_METHODS, UNTUNED_METHODS, build_method
from src.train.epochs import early_stopping_epoch

STEPS = ("split", "stage2", "usefulness", "tpe", "stage3", "rules", "es", "test", "summary")
FAMILIES = ("proposed", "post_expert_gating", "concat_fusion", "static_weight_gating", "single_modality")
COMPARATORS = ("concat_fusion", "post_expert_gating", "static_weight_gating")
ES_RUN = "early_stopping"
S2, S3 = CFG["stage2"], CFG["stage3"]


# ---------------------------------------------------------------------------------------------
# Prosedur pemilihan pada 396 pasien (sama dengan setiap outer fold nested CV, kunci SEP)
# ---------------------------------------------------------------------------------------------
def step_stage2(bank, splits, backbone):
    from src.train import stage2_experts as s2
    return s2.run_outer(bank, splits, backbone, SEP)


def step_usefulness(bank, splits, backbone):
    from src.train.usefulness_targets import build
    for run in ALL_RUNS:
        build(bank, splits, backbone, SEP, run)


def step_tpe(bank, splits, backbone, n_trials):
    import optuna

    from src.train.stage2_experts import require_specialization
    from src.tune.tpe_search import run_search
    require_specialization(backbone, SEP)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for config in CFG["tuning"]["configs"]:
        print(f"\n== {backbone} / test set terpisah / {config} ==")
        run_search(bank, splits, backbone, SEP, config, n_trials)


def step_stage3(bank, splits, backbone):
    from src.train import stage3_routing as s3
    for name in TUNED_METHODS:
        s3.run_method(bank, splits, backbone, SEP, name)
    s3.select_config(backbone, SEP)
    for name in UNTUNED_METHODS:
        s3.run_method(bank, splits, backbone, SEP, name)


def test_predicted(backbone: str) -> list:
    return [s for s in ("sep_test", "sep_refit") if paths.predictions_file(backbone, s, "proposed").exists()]


def step_rules(backbone, force=False):
    from src.eval import predict
    from src.eval.operating_point import choose_outer
    done = test_predicted(backbone)
    if done and not force:
        raise SystemExit(f"Prediksi {done} sudah ada. Nilai operasional harus dipilih SEBELUM pasien test dievaluasi; "
                         "hapus prediksi itu dulu atau pakai --force.")
    predict.main(["--backbone", backbone, "--set", "sep_inner"])
    return choose_outer(backbone, SEP)


# ---------------------------------------------------------------------------------------------
# Final model dengan early stopping (train 316, val 80)
# ---------------------------------------------------------------------------------------------
def _load_experts(path, device) -> ExpertSet:
    ck = torch.load(path, map_location=device, weights_only=False)
    experts = ExpertSet(ck["d"], ck["d_a"])
    experts.load_state_dict(ck["state_dict"])
    return experts.to(device).freeze()


def es_experts(bank: FeatureBank, backbone: str, tr, va, log: dict) -> ExpertSet:
    """Tahap 2 dengan early stopping per modalitas. log['stage2'] diisi kurva dan epoch berhenti."""
    from src.train.stage2_experts import fit_expert
    d = paths.sep_es_dir(backbone)
    h, d_a = bank.h(), CFG["model"]["d_a"]
    cw = class_weights(bank.y[tr]).to(bank.device)
    experts = ExpertSet(bank.d, d_a).to(bank.device)
    log["stage2"] = {}
    for i, m in enumerate(MODALITIES):
        set_seed(SEED)
        probe, train_curve = Expert(bank.d, d_a).to(bank.device), []
        val_curve = fit_expert(probe, h[tr, i], bank.y[tr], cw, S2["max_epochs"], h[va, i], bank.y[va],
                               train_curve=train_curve)
        es = early_stopping_epoch(val_curve)
        set_seed(SEED)                                   # lintasan sama dengan run perekam kurva
        experts.experts[i] = Expert(bank.d, d_a).to(bank.device)
        fit_expert(experts[i], h[tr, i], bank.y[tr], cw, es["epochs"])
        log["stage2"][m] = {**es, "train_curve": train_curve}
        print(f"  expert {m:<5} berhenti di epoch {es['stopped_at']:3d}, terpilih epoch {es['epochs']:3d}  "
              f"validation loss {es['value']:.4f}" + ("  (PERINGATAN: epoch terakhir)" if es["at_cap"] else ""))
    experts = experts.freeze()
    d.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": experts.state_dict(), "d": experts.d, "d_a": experts.d_a,
                "epochs": {m: log["stage2"][m]["epochs"] for m in MODALITIES}, "created": now()}, d / "stage2.pt")
    return experts


def es_settings(backbone: str) -> dict:
    """Hyperparameter tiap metode dari prosedur pemilihan pada 396 pasien (kunci SEP)."""
    from src.train.stage3_routing import tuned_hp, untuned_hp
    sel = selected_config(backbone, SEP)
    out = {}
    for fam, name in (("proposed", sel), ("post_expert_gating", "post_expert_gating"),
                      ("concat_fusion", "concat_fusion"), ("static_weight_gating", "static_weight_gating")):
        hp = tuned_hp(backbone, SEP, name)[0] if name in TUNED_METHODS else untuned_hp(backbone, SEP)
        out[fam] = {"name": name, "hp": hp}
    return out


def step_es(bank: FeatureBank, splits: dict, backbone: str, overwrite=False) -> dict:
    from src.eval.holdout_check import usefulness_tensor
    from src.train.stage3_routing import min_epoch_index, train_stage3
    sep = splits["sep"]
    tr, va = bank.index(sep["train"]), bank.index(sep["val"])
    d = paths.sep_es_dir(backbone)
    log_path = d / "early_stopping.json"
    log = load_json(log_path) if log_path.exists() and not overwrite else {}
    log.update({"backbone": backbone, "n_train": len(sep["train"]), "n_val": len(sep["val"]),
                "patience": CFG["early_stopping"]["patience"], "window": CFG["early_stopping"]["window"]})
    print(f"final model early stopping: train {len(sep['train'])}, val {len(sep['val'])} pasien "
          f"(patience {log['patience']}, rata-rata {log['window']} epoch terakhir)")

    p2 = d / "stage2.pt"
    if p2.exists() and not overwrite and "stage2" in log:
        experts = _load_experts(p2, bank.device)
    else:
        experts = es_experts(bank, backbone, tr, va, log)
        log["stage3"] = {}                               # expert baru: seluruh model Tahap 3 dilatih ulang
        save_json({**log, "created": now()}, log_path)
    epochs2 = [int(log["stage2"][m]["epochs"]) for m in MODALITIES]

    use_logits = None
    log.setdefault("stage3", {})
    for fam, st in es_settings(backbone).items():
        path = d / f"{fam}.pt"
        if path.exists() and not overwrite and fam in log["stage3"]:
            continue
        name, hp = st["name"], st["hp"]
        ul = None
        if name in PROPOSED_CONFIGS:
            if use_logits is None:
                use_logits = usefulness_tensor(bank, tr, epochs2)
            ul = use_logits
        probe = train_stage3(name, bank, {"train": tr, "eval": va}, bank.h(), experts, hp, S3["max_epochs"],
                             record_eval=True, use_logits=ul)
        es = early_stopping_epoch(probe["curve"], min_index=min_epoch_index(name))
        res = train_stage3(name, bank, {"train": tr}, bank.h(), experts, hp, es["epochs"], use_logits=ul)
        torch.save({"name": name, "hp": asdict(hp), "epochs": es["epochs"], "state_dict": res["method"].state_dict(),
                    "created": now()}, path)
        log["stage3"][fam] = {"name": name, "hp": asdict(hp), **es,
                              "train_curve": [r["train_loss"] for r in probe["history"]]}
        save_json({**log, "created": now()}, log_path)
        print(f"  {fam:<22} ({name}) berhenti di epoch {es['stopped_at']:3d}, terpilih epoch {es['epochs']:3d}  "
              f"validation loss {es['value']:.4f}")
    return log


def load_es_method(backbone: str, name: str, device):
    """Satu model final early stopping untuk pengukuran biaya (src.cost). name = nama metode seperti
    cost_configs: konfigurasi terpilih (proposed_entropy / proposed_curriculum), pembanding, atau single_modality."""
    d = paths.sep_es_dir(backbone)
    if not (d / "stage2.pt").exists():
        raise SystemExit(f"{d / 'stage2.pt'} belum ada. Jalankan langkah es dulu.")
    experts = _load_experts(d / "stage2.pt", device)
    if name == "single_modality":
        return build_method(name, experts).to(device).eval()
    fam = "proposed" if name in PROPOSED_CONFIGS else name
    ck = torch.load(d / f"{fam}.pt", map_location=device, weights_only=False)
    if ck["name"] != name:
        raise SystemExit(f"{d / (fam + '.pt')} berisi {ck['name']}, bukan {name} (konfigurasi terpilih berubah?)")
    method = build_method(name, experts, ck["hp"]).to(device)
    method.load_state_dict(ck["state_dict"])
    return method.eval()


def es_models(bank: FeatureBank, backbone: str) -> dict:
    d = paths.sep_es_dir(backbone)
    experts = _load_experts(d / "stage2.pt", bank.device)
    models = {"single_modality": build_method("single_modality", experts).to(bank.device).eval()}
    for fam, st in es_settings(backbone).items():
        path = d / f"{fam}.pt"
        if not path.exists():
            raise SystemExit(f"{path} belum ada. Jalankan langkah es dulu.")
        method = build_method(st["name"], experts, asdict(st["hp"])).to(bank.device)
        method.load_state_dict(torch.load(path, map_location=bank.device, weights_only=False)["state_dict"])
        models[fam] = method.eval()
    return models


# ---------------------------------------------------------------------------------------------
# Evaluasi satu kali pada 99 pasien test
# ---------------------------------------------------------------------------------------------
def evaluate_set(backbone: str, split_set: str, n_boot: int) -> dict:
    from src.eval.bootstrap import noninferiority
    from src.eval.patterns import load_main, performance_tables
    res = paths.results_dir(backbone, split_set)
    res.mkdir(parents=True, exist_ok=True)
    by_pattern, full, mean15, _ = performance_tables(backbone, split_set, FAMILIES)
    full.to_csv(res / "performance_full.csv", index=False)
    mean15.to_csv(res / "performance_mean15.csv", index=False)
    by_pattern.to_csv(res / "performance_by_pattern.csv", index=False)
    ni = noninferiority(load_main(backbone, split_set, FAMILIES), split_set, n_boot)
    ni.to_csv(res / "bootstrap.csv", index=False)
    return {"full": full, "mean15": mean15, "bootstrap": ni}


def step_test(bank: FeatureBank, splits: dict, backbone: str, n_boot: int) -> dict:
    from src.eval import predict
    from src.eval.holdout_check import predict_frames, save_frames
    op = paths.operating_points_json(backbone, SEP)
    if not op.exists():
        raise SystemExit(f"{op} belum ada. Jalankan langkah rules dulu.")
    chosen = load_json(op)["chosen"]
    frames = defaultdict(list)
    predict_frames(bank, es_models(bank, backbone), splits["sep"]["test"], SEP, chosen, frames, run=ES_RUN)
    save_frames(backbone, "sep_test", frames)
    predict.main(["--backbone", backbone, "--set", "sep_refit"])
    out = {s: evaluate_set(backbone, s, n_boot) for s in ("sep_test", "sep_refit")}
    for s, o in out.items():
        b = o["bootstrap"]
        print(f"\n== {s}: non-inferiority Top-p ==")
        print(b[b["rule"] == "top_p"][["comparator", "condition", "delta_auc", "ci_low", "ci_high", "non_inferior"]]
              .round(4).to_string(index=False))
    return out


# ---------------------------------------------------------------------------------------------
# Ringkasan dan perbandingan
# ---------------------------------------------------------------------------------------------
SOURCES = (("nested CV (495 pasien)", "test"), ("holdout lama (kandidat outer fold)", "holdout_check"),
           ("test terpisah, refit 396 epoch tetap", "sep_refit"), ("test terpisah, early stopping", "sep_test"))


def comparison(backbone: str) -> pd.DataFrame:
    rows = []
    for name, sub in SOURCES:
        res = paths.results_dir(backbone, sub)
        if not (res / "bootstrap.csv").exists():
            continue
        perf = pd.read_csv(res / "performance_full.csv").set_index("label")
        perf15 = pd.read_csv(res / "performance_mean15.csv").set_index("label")
        b = pd.read_csv(res / "bootstrap.csv")
        b = b[b["rule"] == "top_p"]
        row = {"sumber": name, "n_test": int(perf["n"].max()) if "n" in perf else None}
        for lab in ("proposed_top_p", "pre_execution_gating", *COMPARATORS):
            key = lab if lab in perf.index else None
            if key is not None:
                row[f"AUC lengkap {lab}"] = perf.loc[key, "auc"]
                row[f"expert lengkap {lab}"] = perf.loc[key, "mean_experts"]
                if key in perf15.index:
                    row[f"AUC 15 pola {lab}"] = perf15.loc[key, "auc"]
        for _, r in b.iterrows():
            tag = f"{r['condition']} vs {r['comparator']}"
            row[f"selisih {tag}"] = r["delta_auc"]
            row[f"IK bawah {tag}"] = r["ci_low"]
            row[f"non-inferior {tag}"] = bool(r["non_inferior"])
        rows.append(row)
    return pd.DataFrame(rows)


def step_summary(backbone: str) -> dict:
    sel = load_json(paths.selection_json(backbone, SEP))
    op = load_json(paths.operating_points_json(backbone, SEP))
    s2 = load_json(paths.stage2_epochs_json(backbone, SEP))["modalities"]
    es = load_json(paths.sep_es_dir(backbone) / "early_stopping.json")
    out = {"created": now(), "backbone": backbone, "n": {k: len(load_splits()["sep"][k]) for k in ("train", "val", "test")},
           "selected": sel["selected"], "L_cv": sel["L_cv"], "operating_points": op["chosen"],
           "cv_epochs_stage2": {m: int(s2[m]["epochs"]) for m in MODALITIES},
           "es_epochs_stage2": {m: es["stage2"][m]["epochs"] for m in MODALITIES},
           "es_stopped_stage2": {m: es["stage2"][m]["stopped_at"] for m in MODALITIES},
           "es_epochs_stage3": {f: v["epochs"] for f, v in es["stage3"].items()},
           "es_stopped_stage3": {f: v["stopped_at"] for f, v in es["stage3"].items()},
           "patience": es["patience"], "window": es["window"]}
    res = paths.results_dir(backbone, "sep_test")
    res.mkdir(parents=True, exist_ok=True)
    save_json(out, res / "summary.json")
    tab = comparison(backbone)
    tab.to_csv(res / "comparison.csv", index=False)
    print(f"konfigurasi {out['selected']}, nilai operasional {out['operating_points']}")
    print(f"epoch Tahap 2 CV {out['cv_epochs_stage2']} | early stopping {out['es_epochs_stage2']}")
    print(f"epoch Tahap 3 early stopping {out['es_epochs_stage3']}")
    keep = ["sumber", "n_test"] + [c for c in tab.columns if c.startswith(("AUC lengkap", "IK bawah full",
                                                                           "non-inferior full"))]
    print("\n" + tab[keep].round(3).T.to_string(header=False))
    print(f"\ntersimpan: {res / 'comparison.csv'}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--steps", nargs="+", default=list(STEPS), choices=STEPS)
    ap.add_argument("--n-trials", type=int, default=CFG["tuning"]["n_trials"])
    ap.add_argument("--n-boot", type=int, default=CFG["eval"]["n_bootstrap"])
    ap.add_argument("--overwrite", action="store_true", help="latih ulang final model early stopping")
    ap.add_argument("--force", action="store_true", help="pilih ulang nilai operasional walau test sudah diprediksi")
    args = ap.parse_args(argv)

    if "split" in args.steps:
        print("\n### test set terpisah: split")
        add_sep()
    splits = load_splits()
    need_bank = set(args.steps) & {"stage2", "usefulness", "tpe", "stage3", "es", "test"}
    bank = FeatureBank(args.backbone, get_device()) if need_bank else None
    for step in args.steps:
        if step == "split":
            continue
        print(f"\n### test set terpisah: {step}")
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
            step_rules(args.backbone, args.force)
        elif step == "es":
            step_es(bank, splits, args.backbone, args.overwrite)
        elif step == "test":
            step_test(bank, splits, args.backbone, args.n_boot)
        else:
            step_summary(args.backbone)
    return 0


if __name__ == "__main__":
    sys.exit(main())
