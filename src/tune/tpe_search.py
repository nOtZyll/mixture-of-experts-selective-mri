"""§11 Hyperparameter tuning: TPE dengan inner 5-fold CV di data pengembangan tiap outer fold, Tahap 3 saja.

Per outer fold: 3 konfigurasi (post_expert_gating, proposed_entropy, proposed_curriculum) x 40 trial. Tiap trial
melatih 5 model (satu per inner fold) selama max_epochs sambil merekam L_val fold eval-nya (rata-rata WCE atas
15 pola). Objective = MINIMUM kurva L_val gabungan kelima fold yang dihaluskan (src.train.epochs); epoch di titik
itu ikut disimpan sebagai bagian hyperparameter (best_epochs). Tidak ada early stopping per fold, jadi fold eval
tidak dipakai memilih epoch secara terpisah. Setelah tiap fold, objective sementara dilaporkan ke MedianPruner.
Pasien uji outer fold tidak pernah dipakai. Study disimpan di SQLite per outer fold sehingga dapat dilanjutkan.

Output: outputs/tuning/{backbone}/outer{o}/{config}.json  (+ optuna.db)
Jalankan:  python -m src.tune.tpe_search --backbone dinov2_vitb14 [--outer 0 1]
"""
import argparse
import json
import sys
import time

import optuna

from src import paths
from src.common import get_device, now, save_json
from src.config import BACKBONES, CFG, OUTER_FOLDS, outer_offset, parse_outer
from src.data.datasets import FeatureBank
from src.data.splits import load_splits
from src.models.methods import PROPOSED_CONFIGS
from src.train.epochs import choose_epochs
from src.train.stage2_experts import require_specialization
from src.train.stage3_routing import HP, inner_curves, inner_folds_data, min_epoch_index

TCFG = CFG["tuning"]


def suggest_hp(trial: optuna.Trial, config: str) -> HP:
    sp = TCFG["space"]
    return HP(
        lr_head=trial.suggest_float("lr_head", *sp["lr_head"], log=True),
        lr_router=trial.suggest_float("lr_router", *sp["lr_router"], log=True),
        weight_decay=trial.suggest_float("weight_decay", *sp["weight_decay"], log=True),
        p_gate=trial.suggest_float("p_gate", *sp["p_gate"]),
        beta=trial.suggest_float("beta", *sp["beta"], log=True) if config == "proposed_entropy" else 0.0,
        lambda_use=trial.suggest_float("lambda_use", *sp["lambda_use"], log=True) if config in PROPOSED_CONFIGS else 0.0,
        tau_use=trial.suggest_float("tau_use", *sp["tau_use"], log=True) if config in PROPOSED_CONFIGS else 0.25,
    )


def space_fingerprint() -> str:
    """Ruang pencarian + rancangan router + pengaturan split, Tahap 2-3, dan pemilihan epoch.
    Berubah = hasil study lama tidak berlaku lagi."""
    return json.dumps({"space": TCFG["space"], "router": CFG["model"]["router"], "stage2": CFG["stage2"],
                       "stage3": CFG["stage3"], "split": CFG["split"], "epoch_selection": CFG["epoch_selection"]},
                      sort_keys=True)


def check_study_space(study: optuna.Study, config: str) -> None:
    """Tolak melanjutkan study yang dibuat dengan rancangan lain."""
    fp = space_fingerprint()
    if study.trials and study.user_attrs.get("space") != fp:
        raise SystemExit(f"Study '{config}' dibuat dengan ruang pencarian / rancangan yang berbeda, jadi trial lamanya "
                         "tidak berlaku. Arsipkan dulu hasil putaran lama dengan tools/archive_round.py.")
    study.set_user_attr("space", fp)


def initial_params(config: str) -> dict:
    p = dict(TCFG["initial"])
    if config != "proposed_entropy":
        p.pop("beta")
    if config not in PROPOSED_CONFIGS:
        p.pop("lambda_use")
        p.pop("tau_use")
    return p


def run_search(bank, splits, backbone: str, outer: int, config: str, n_trials: int):
    folds = inner_folds_data(bank, splits, backbone, config, outer)
    min_index = min_epoch_index(config)

    def objective(trial):
        hp = suggest_hp(trial, config)
        t0 = time.perf_counter()

        def after_fold(k, curves, sizes):
            trial.report(choose_epochs(curves, sizes, min_index)["value"], k)
            if trial.should_prune():
                raise optuna.TrialPruned()

        curves, sizes = inner_curves(config, bank, folds, hp, after_fold=after_fold)
        sel = choose_epochs(curves, sizes, min_index)
        trial.set_user_attr("epochs", sel["epochs"])
        trial.set_user_attr("at_cap", sel["at_cap"])
        trial.set_user_attr("curve", sel["smoothed"])
        trial.set_user_attr("seconds", time.perf_counter() - t0)
        return sel["value"]

    db = paths.tuning_db(backbone, outer)
    db.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=config, storage=f"sqlite:///{db.as_posix()}", load_if_exists=True, direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=CFG["seeds"]["optuna"] + outer_offset(outer)),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=TCFG["pruner_startup_trials"],
                                           n_warmup_steps=TCFG["pruner_warmup_steps"]),
    )
    check_study_space(study, config)
    finished = [t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE,
                                                       optuna.trial.TrialState.PRUNED)]
    if not study.trials:
        study.enqueue_trial(initial_params(config))          # nilai awal Tabel 3.5 sebagai trial pertama
    remaining = n_trials - len(finished)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, callbacks=[_print_trial])

    states = [t.state for t in study.trials]
    best = study.best_trial
    out = {
        "created": now(), "backbone": backbone, "outer": outer, "config": config,
        "objective": "min kurva L_val inner CV gabungan (dihaluskan)",
        "best_params": dict(best.params), "best_value": best.value, "best_epochs": int(best.user_attrs["epochs"]),
        "best_at_cap": bool(best.user_attrs["at_cap"]), "best_curve": best.user_attrs["curve"],
        "best_trial": best.number,
        "n_complete": states.count(optuna.trial.TrialState.COMPLETE),
        "n_pruned": states.count(optuna.trial.TrialState.PRUNED),
        "n_failed": states.count(optuna.trial.TrialState.FAIL),
        "trials": [{"number": t.number, "state": t.state.name, "value": t.value, "params": t.params,
                    **{k: v for k, v in t.user_attrs.items() if k != "curve"}} for t in study.trials],
    }
    if config != "proposed_entropy":
        out["best_params"]["beta"] = 0.0
    save_json(out, paths.tuning_json(backbone, outer, config))
    print(f"{backbone} outer{outer} / {config}: L_cv terbaik {best.value:.4f} pada {out['best_epochs']} epoch  "
          f"{best.params}  (selesai {out['n_complete']}, prune {out['n_pruned']})"
          + ("  PERINGATAN: epoch terpilih = max_epochs" if out["best_at_cap"] else ""))


def _print_trial(study, trial):
    v = "pruned" if trial.value is None else f"{trial.value:.4f} @ {trial.user_attrs.get('epochs')} ep"
    print(f"    trial {trial.number:3d} {trial.state.name:<8} L_cv {v}  terbaik {study.best_value:.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--outer", nargs="+", type=parse_outer, default=list(OUTER_FOLDS), help="0..4 atau full")
    ap.add_argument("--configs", nargs="+", default=TCFG["configs"], choices=TCFG["configs"])
    ap.add_argument("--n-trials", type=int, default=TCFG["n_trials"])
    ap.add_argument("--ignore-gate", action="store_true")
    args = ap.parse_args(argv)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    bank = FeatureBank(args.backbone, get_device())
    splits = load_splits()
    for o in args.outer:
        if not args.ignore_gate:
            require_specialization(args.backbone, o)
        for config in args.configs:
            print(f"\n== {args.backbone} / outer{o} / {config} ==")
            run_search(bank, splits, args.backbone, o, config, args.n_trials)
    return 0


if __name__ == "__main__":
    sys.exit(main())
