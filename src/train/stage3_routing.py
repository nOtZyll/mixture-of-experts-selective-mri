"""§10.3 Tahap 3: training routing + fusion, dan §11.5 pemilihan konfigurasi, per outer fold.

Satu seed. Aturan keputusan TIDAK PERNAH dipakai di sini: saat training seluruh expert tersedia dijalankan.
Tanpa early stopping: setiap run dilatih tepat `epochs` epoch. Jumlah epoch dipilih dari kurva L_val inner CV
gabungan (src.train.epochs): untuk metode yang di-tuning bersama hyperparameter-nya di TPE, untuk concat dan
static dari kurvanya sendiri.

Urutan (--methods all), per outer fold:
  1. post_expert_gating, proposed_entropy, proposed_curriculum  (hyperparameter + epoch terbaik TPE) -> cv0..cv4, final
  2. pemilihan konfigurasi anti-collapse: objective inner CV TPE lebih rendah -> outputs/selection/{backbone}/outer{o}.json
  3. concat_fusion, static_weight_gating (lr_head, lr_router, weight_decay dari konfigurasi terpilih; epoch dari
     kurva inner CV-nya sendiri)

Run cvk: train = dev tanpa inner fold k, L_val direkam pada inner fold k (prediksi out-of-fold).
Run final: train = seluruh dev, jumlah epoch sama; loss pasien uji TIDAK direkam.

Output: outputs/checkpoints/{backbone}/outer{o}/stage3/{method}/{run}.pt
Jalankan:  python -m src.train.stage3_routing --backbone dinov2_vitb14 --methods all [--outer 0 1]
"""
import argparse
import copy
import sys
from dataclasses import asdict, dataclass

import numpy as np
import torch

from src import paths
from src.common import PATTERNS, autocast, get_device, load_json, now, pattern_tensor, save_json, set_seed
from src.config import ALL_RUNS, BACKBONES, CFG, CV_RUNS, FINAL_RUN, M, OUTER_FOLDS, SEED, parse_outer
from src.data.datasets import FeatureBank
from src.data.splits import get_run, load_splits
from src.losses.curriculum import LinearPacing, difficulty_scores
from src.losses.entropy import entropy_regularized_loss
from src.losses.usefulness import usefulness_loss, usefulness_target
from src.losses.wce import class_weights, weighted_ce
from src.models.checkpoints import load_experts, load_stage3_meta, save_method
from src.models.methods import PROPOSED_CONFIGS, STAGE3_METHODS, TUNED_METHODS, UNTUNED_METHODS, build_method
from src.train.epochs import choose_epochs
from src.train.stage2_experts import require_specialization
from src.train.usefulness_targets import usefulness_logits

S3 = CFG["stage3"]


@dataclass
class HP:
    lr_head: float = 1e-3
    lr_router: float = 1e-3
    weight_decay: float = 1e-4
    p_gate: float = 0.3
    beta: float = 0.0
    lambda_use: float = 0.0     # bobot loss kegunaan expert (§9.4), hanya metode yang diusulkan
    tau_use: float = 0.25


def sample_availability(n: int, keep_prob: float, device) -> torch.Tensor:
    """Pers. 2.20: c_i ~ Bernoulli(0.5) independen; sampling diulang untuk baris yang seluruhnya 0."""
    c = (torch.rand(n, M, device=device) < keep_prob).float()
    empty = c.sum(-1) == 0
    while empty.any():
        c[empty] = (torch.rand(int(empty.sum()), M, device=device) < keep_prob).float()
        empty = c.sum(-1) == 0
    return c


@torch.no_grad()
def validation_loss(method, h, center, y, cw) -> float:
    """L_val: rata-rata WCE suatu set pasien atas 15 pola, seluruh expert tersedia dijalankan."""
    method.eval()
    losses = []
    for pat in PATTERNS:
        c = pattern_tensor(pat, len(y), h.device)
        with autocast(h.device):
            logits, _ = method.forward_train(h, center, c)
        losses.append(weighted_ce(logits, y, cw).item())
    return float(np.mean(losses))


def min_epoch_index(name: str) -> int:
    """Curriculum: epoch terpilih minimal E_c (sebelum itu model belum melihat seluruh data)."""
    return CFG["curriculum"]["E_c"] if name == "proposed_curriculum" else 0


def train_stage3(name: str, bank: FeatureBank, idx: dict, h: torch.Tensor, experts, hp: HP, epochs: int,
                 record_eval: bool = False, use_logits: torch.Tensor | None = None, log=None) -> dict:
    """Satu run Tahap 3, tepat `epochs` epoch. idx: indeks 'train' (dan 'eval' bila record_eval).
    record_eval: rekam L_val pada idx['eval'] tiap epoch (hanya run inner; tidak memengaruhi training).
    use_logits: logit expert cross-fit (N, 4, 2) untuk target loss kegunaan (§9.4)."""
    set_seed(SEED)
    device = bank.device
    method = build_method(name, copy.deepcopy(experts), asdict(hp)).to(device)
    groups = method.param_groups()
    param_groups = [{"params": groups["router"], "lr": hp.lr_router},
                    {"params": groups["head"], "lr": hp.lr_head}]
    opt = torch.optim.AdamW([g for g in param_groups if g["params"]], weight_decay=hp.weight_decay)

    tr = idx["train"]
    cw = class_weights(bank.y[tr]).to(device)
    if record_eval:
        ev = idx["eval"]
        h_ev, c_ev, y_ev = h[ev], bank.center[ev], bank.y[ev]

    pacing = None
    if name == "proposed_curriculum":
        diff = difficulty_scores(method.experts, h[tr], bank.y[tr])
        pacing = LinearPacing(tr[diff.argsort()])            # mudah -> sulit
    use_entropy = name == "proposed_entropy"
    use_usefulness = name in PROPOSED_CONFIGS and hp.lambda_use > 0
    crossfit = S3["usefulness_target"] == "crossfit"
    if use_usefulness and crossfit:
        if use_logits is None:
            raise ValueError(f"{name}: target kegunaan crossfit membutuhkan use_logits")
        assert not torch.isnan(use_logits[tr]).any(), f"{name}: ada pasien train tanpa logit cross-fit"

    history = []
    bs = S3["batch_size"]
    for epoch in range(int(epochs)):
        method.train()
        pool = pacing.pool(epoch) if pacing is not None else tr
        perm = pool[torch.randperm(len(pool), device=device)]
        train_losses = []
        for i in range(0, len(perm), bs):
            b = perm[i: i + bs]
            c = sample_availability(len(b), S3["modality_keep_prob"], device)
            with autocast(device):
                logits, w = method.forward_train(h[b], bank.center[b], c)
            loss = weighted_ce(logits, bank.y[b], cw)
            if use_entropy:
                loss = entropy_regularized_loss(loss, w, c, hp.beta)
            if use_usefulness:
                if crossfit:
                    e = use_logits[b]                        # expert yang tidak pernah melihat pasien b
                else:
                    with torch.no_grad():
                        _, e = method.experts(h[b])          # v2: expert Tahap 2 pada pasien train-nya sendiri
                q = usefulness_target(e, bank.y[b], c, hp.tau_use)
                loss = loss + hp.lambda_use * usefulness_loss(w, q, c)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            train_losses.append(loss.item())
        row = {"epoch": epoch, "train_loss": float(np.mean(train_losses)), "n_pool": len(pool)}
        if record_eval:
            row["L_val"] = validation_loss(method, h_ev, c_ev, y_ev, cw)
        history.append(row)
        if log:
            log(f"    epoch {epoch:3d}  train {row['train_loss']:.4f}" + (f"  L_val {row['L_val']:.4f}" if record_eval else ""))
    method.eval()
    return {"method": method, "history": history,
            "curve": [r["L_val"] for r in history] if record_eval else None}


def inner_folds_data(bank, splits, backbone: str, name: str, outer: int) -> list:
    """(run, idx, experts, use_logits) untuk run cv0..cv4 outer fold ini."""
    out = []
    for run in CV_RUNS:
        r = get_run(splits, outer, run)
        out.append((run, bank.run_index(r), load_experts(backbone, outer, run, bank.device),
                    usefulness_logits(bank, splits, backbone, name, outer, run)))
    return out


def inner_curves(name, bank, folds, hp: HP, max_epochs: int = S3["max_epochs"], after_fold=None):
    """Latih tiap run inner max_epochs sambil merekam L_val; after_fold(k, curves, sizes) dipanggil tiap fold
    (dipakai pruner TPE). Kembalian (curves, sizes)."""
    curves, sizes = [], []
    for k, (run, idx, experts, use_logits) in enumerate(folds):
        res = train_stage3(name, bank, idx, bank.h(), experts, hp, max_epochs, record_eval=True, use_logits=use_logits)
        curves.append(res["curve"])
        sizes.append(len(idx["eval"]))
        if after_fold is not None:
            after_fold(k, curves, sizes)
    return curves, sizes


# ---------------------------------------------------------------------------------------------
# Hyperparameter, epoch, dan pemilihan konfigurasi
# ---------------------------------------------------------------------------------------------
def tuned_hp(backbone: str, outer: int, name: str) -> tuple[HP, int]:
    path = paths.tuning_json(backbone, outer, name)
    if not path.exists():
        raise SystemExit(f"{path} belum ada. Jalankan src.tune.tpe_search dulu.")
    j = load_json(path)
    p = j["best_params"]
    proposed = name in PROPOSED_CONFIGS
    hp = HP(lr_head=p["lr_head"], lr_router=p["lr_router"], weight_decay=p["weight_decay"],
            p_gate=p["p_gate"], beta=p.get("beta", 0.0) if name == "proposed_entropy" else 0.0,
            lambda_use=p.get("lambda_use", 0.0) if proposed else 0.0, tau_use=p.get("tau_use", 0.25))
    return hp, int(j["best_epochs"])


def untuned_hp(backbone: str, outer: int) -> HP:
    """§11.5 butir 4: lr_head, lr_router, weight_decay dari konfigurasi terpilih; p_gate tidak berlaku."""
    hp, _ = tuned_hp(backbone, outer, load_json(paths.selection_json(backbone, outer))["selected"])
    return HP(lr_head=hp.lr_head, lr_router=hp.lr_router, weight_decay=hp.weight_decay, p_gate=0.0, beta=0.0,
              lambda_use=0.0)


def untuned_epochs(bank, splits, backbone: str, outer: int, name: str, hp: HP, overwrite=False) -> int:
    """Epoch concat / static dari kurva inner CV-nya sendiri (disimpan, dilewati bila sudah ada)."""
    path = paths.stage3_epochs_json(backbone, outer, name)
    if path.exists() and not overwrite:
        return int(load_json(path)["epochs"])
    curves, sizes = inner_curves(name, bank, inner_folds_data(bank, splits, backbone, name, outer), hp)
    sel = choose_epochs(curves, sizes, min_epoch_index(name))
    save_json({"created": now(), "backbone": backbone, "outer": outer, "method": name, "hp": asdict(hp),
               **sel, "per_fold": curves, "sizes": sizes}, path)
    return int(sel["epochs"])


def cv_objective(backbone: str, outer: int, name: str) -> float:
    """Objective inner CV (L_val gabungan yang dihaluskan pada epoch terpilih)."""
    if name in TUNED_METHODS:
        return float(load_json(paths.tuning_json(backbone, outer, name))["best_value"])
    return float(load_json(paths.stage3_epochs_json(backbone, outer, name))["value"])


def select_config(backbone: str, outer: int) -> dict:
    """§11.5 butir 3: konfigurasi dengan objective inner CV terendah."""
    lv = {name: cv_objective(backbone, outer, name) for name in PROPOSED_CONFIGS}
    sel = min(PROPOSED_CONFIGS, key=lambda n: lv[n])
    out = {"created": now(), "backbone": backbone, "outer": outer, "selected": sel, "L_cv": lv,
           "rule": "objective inner CV TPE (L_val gabungan, epoch terpilih); lebih rendah terpilih"}
    save_json(out, paths.selection_json(backbone, outer))
    print(f"  outer{outer}: terpilih {sel}  ({', '.join(f'{n} {v:.4f}' for n, v in lv.items())})")
    return out


def run_method(bank, splits, backbone, outer, name, runs=ALL_RUNS, overwrite=False, verbose=False):
    if name in TUNED_METHODS:
        hp, epochs = tuned_hp(backbone, outer, name)
    else:
        hp = untuned_hp(backbone, outer)
        epochs = untuned_epochs(bank, splits, backbone, outer, name, hp, overwrite)
    for run in runs:
        if paths.stage3_ckpt(backbone, outer, name, run).exists() and not overwrite:
            continue
        r = get_run(splits, outer, run)
        inner = run != FINAL_RUN
        res = train_stage3(name, bank, bank.run_index(r), bank.h(), load_experts(backbone, outer, run, bank.device),
                           hp, epochs, record_eval=inner, log=print if verbose else None,
                           use_logits=usefulness_logits(bank, splits, backbone, name, outer, run))
        save_method(res["method"], name, backbone, outer, run, asdict(hp),
                    {"outer": outer, "run": run, "seed": SEED, "epochs": epochs, "history": res["history"],
                     "L_val": res["curve"][-1] if inner else None,
                     "usefulness_target": S3["usefulness_target"], "created": now()})
    print(f"  outer{outer} {name}: {epochs} epoch, run {', '.join(runs)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--methods", nargs="+", default=["all"], help=f"all, select, atau {', '.join(STAGE3_METHODS)}")
    ap.add_argument("--outer", nargs="+", type=parse_outer, default=list(OUTER_FOLDS), help="0..4 atau full")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="cetak loss tiap epoch")
    ap.add_argument("--ignore-gate", action="store_true", help="lewati gerbang matriks spesialisasi")
    args = ap.parse_args(argv)

    steps = (list(TUNED_METHODS) + ["select"] + list(UNTUNED_METHODS)) if args.methods == ["all"] else args.methods
    bank = FeatureBank(args.backbone, get_device())
    splits = load_splits()
    for o in args.outer:
        if not args.ignore_gate:
            require_specialization(args.backbone, o)
        print(f"\n== {args.backbone} / outer{o} ==")
        for step in steps:
            if step == "select":
                select_config(args.backbone, o)
            else:
                run_method(bank, splits, args.backbone, o, step, overwrite=args.overwrite, verbose=args.verbose)
    return 0


if __name__ == "__main__":
    sys.exit(main())
