"""Pemeriksaan train/val/test (arahan pembimbing, 16 November 2026), pendukung nested CV dan final model.

Satu split stratified di awal (splits/folds.json, kunci 'holdout'): train 64%, val 16%, test 20%.
Kandidat = konfigurasi terpilih kelima outer fold nested CV. Kandidat o terdiri atas:
  Tahap 2   jumlah epoch tiap modalitas outer fold o
  Tahap 3   metode yang diusulkan: konfigurasi terpilih outer fold o (entropy / curriculum) beserta
            hyperparameter dan epoch TPE-nya; Post-Expert Gating: hyperparameter dan epoch TPE outer fold o;
            Concatenation Fusion dan Static-Weight Gating: hyperparameter dan epoch outer fold o
  aturan    nilai operasional Top-p, Top-k, threshold outer fold o
Prosedur:
  1. setiap kandidat dilatih di train (expert, target kegunaan cross-fit di dalam train, lalu Tahap 3)
  2. setiap metode memilih kandidat terbaiknya di val (holdout_check.selection: L_val terendah atau AUC tertinggi);
     pasien test belum disentuh
  3. kandidat terpilih tiap metode diprediksi SATU kali di test (15 pola), lalu non-inferiority dihitung
Catatan untuk pelaporan: hyperparameter kandidat dipilih di nested CV yang datanya mencakup pasien test split ini,
dan prediksi seluruh pasien sudah dilihat di nested CV. Karena itu hasil ini pendukung, bukan hasil utama.

Output: outputs/checkpoints/{backbone}/holdout/candidate{o}/...
        outputs/predictions/{backbone}/holdout_val/*.parquet, holdout_test/*.parquet  (kolom outer = kandidat)
        outputs/results/{backbone}/holdout_check/ selection.csv, selection.json, performance_full.csv,
            performance_mean15.csv, bootstrap.csv
Jalankan:  python -m src.eval.holdout_check --backbone dinov2_vitb14
"""
import argparse
import sys
from collections import defaultdict
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch

from src import paths
from src.common import FULL_PATTERN, PATTERNS, get_device, load_json, now, pattern_str, pattern_tensor, save_json, set_seed
from src.config import BACKBONES, CFG, M, MODALITIES, OUTER_FOLDS, SEED, T1C
from src.data.datasets import FeatureBank
from src.data.splits import load_splits, require_final_splits
from src.eval.bootstrap import noninferiority
from src.eval.metrics import auc_rows
from src.eval.operating_point import assert_rule_equivalence, pattern_state, rule_output
from src.eval.patterns import performance_tables
from src.eval.predict import frame
from src.inference.decision_rules import RULES
from src.losses.wce import class_weights, weighted_ce
from src.models.checkpoints import selected_config
from src.models.expert import Expert, ExpertSet
from src.models.methods import PROPOSED_CONFIGS, build_method
from src.train.stage2_experts import chosen_epochs, fit_expert
from src.train.stage3_routing import train_stage3, tuned_hp, untuned_hp, validation_loss
from src.train.usefulness_targets import crossfit_logits

HCFG = CFG["holdout_check"]
FAMILIES = ("proposed", "post_expert_gating", "concat_fusion", "static_weight_gating", "single_modality")
FULL = pattern_str(FULL_PATTERN)
RUN = "holdout"


def train_experts(bank: FeatureBank, tr: torch.Tensor, epochs: list[int]) -> ExpertSet:
    """Prosedur Tahap 2 (sama dengan run_stage2) pada pasien train split ini, jumlah epoch tetap."""
    h, d_a = bank.h(), CFG["model"]["d_a"]
    cw = class_weights(bank.y[tr]).to(bank.device)
    experts = ExpertSet(bank.d, d_a).to(bank.device)
    for i in range(M):
        set_seed(SEED)
        experts.experts[i] = Expert(bank.d, d_a).to(bank.device)
        fit_expert(experts[i], h[tr, i], bank.y[tr], cw, epochs[i])
    return experts.freeze()


def usefulness_tensor(bank: FeatureBank, tr: torch.Tensor, epochs: list[int]) -> torch.Tensor:
    """Logit cross-fit (N_bank, 4, 2) untuk pasien train, NaN untuk pasien lain (§9.4)."""
    logits, _ = crossfit_logits(bank.h()[tr], bank.y[tr], epochs, CFG["stage3"]["usefulness_inner_folds"],
                                CFG["seeds"]["split"], CFG["model"]["d_a"])
    out = torch.full((len(bank), M, 2), float("nan"), device=bank.device)
    out[tr] = logits
    return out


def candidate_settings(backbone: str, o: int) -> dict:
    """Hyperparameter, epoch, dan nilai operasional kandidat o (semuanya hasil nested CV outer fold o)."""
    sel = selected_config(backbone, o)
    methods = {}
    for fam in ("proposed", "post_expert_gating"):
        name = sel if fam == "proposed" else fam
        hp, ep = tuned_hp(backbone, o, name)
        methods[fam] = {"name": name, "hp": hp, "epochs": ep}
    for fam in ("concat_fusion", "static_weight_gating"):
        ep = int(load_json(paths.stage3_epochs_json(backbone, o, fam))["epochs"])
        methods[fam] = {"name": fam, "hp": untuned_hp(backbone, o), "epochs": ep}
    return {"stage2_epochs": chosen_epochs(backbone, o), "methods": methods,
            "operating_points": load_json(paths.operating_points_json(backbone, o))["chosen"]}


def fit_candidate(bank: FeatureBank, tr: torch.Tensor, backbone: str, o: int, overwrite: bool = False) -> dict:
    """Latih seluruh metode kandidat o di train; checkpoint disimpan, dimuat ulang bila sudah ada."""
    st = candidate_settings(backbone, o)
    d = paths.holdout_ckpt_dir(backbone, o)
    p2 = d / "stage2.pt"
    if p2.exists() and not overwrite:
        ck = torch.load(p2, map_location=bank.device, weights_only=False)
        experts = ExpertSet(ck["d"], ck["d_a"])
        experts.load_state_dict(ck["state_dict"])
        experts = experts.to(bank.device).freeze()
    else:
        experts = train_experts(bank, tr, st["stage2_epochs"])
        d.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": experts.state_dict(), "d": experts.d, "d_a": experts.d_a,
                    "epochs": dict(zip(MODALITIES, st["stage2_epochs"])), "created": now()}, p2)
    models = {"single_modality": build_method("single_modality", experts).to(bank.device).eval()}
    use_logits = None
    for fam, m in st["methods"].items():
        path = d / f"{fam}.pt"
        method = build_method(m["name"], experts, asdict(m["hp"])).to(bank.device)
        if path.exists() and not overwrite:
            method.load_state_dict(torch.load(path, map_location=bank.device, weights_only=False)["state_dict"])
        else:
            if m["name"] in PROPOSED_CONFIGS and use_logits is None:
                use_logits = usefulness_tensor(bank, tr, st["stage2_epochs"])
            res = train_stage3(m["name"], bank, {"train": tr}, bank.h(), experts, m["hp"], m["epochs"],
                               use_logits=use_logits if m["name"] in PROPOSED_CONFIGS else None)
            method = res["method"]
            torch.save({"name": m["name"], "hp": asdict(m["hp"]), "epochs": m["epochs"], "candidate": o,
                        "state_dict": method.state_dict(), "created": now()}, path)
        models[fam] = method.eval()
    print(f"  kandidat {o}: {st['methods']['proposed']['name']}, epoch Tahap 2 "
          f"{dict(zip(MODALITIES, st['stage2_epochs']))}, Tahap 3 "
          + ", ".join(f"{f} {m['epochs']}" for f, m in st["methods"].items()))
    return {"settings": st, "models": models}


@torch.no_grad()
def val_scores(bank: FeatureBank, models: dict, tr: torch.Tensor, ev: torch.Tensor, chosen: dict) -> dict:
    """L_val (rata-rata WCE 15 pola) dan AUC kondisi lengkap setiap metode pada pasien ev."""
    h, center, y = bank.h()[ev], bank.center[ev], bank.y[ev]
    cw = class_weights(bank.y[tr]).to(bank.device)
    yn = y.cpu().numpy()
    c_full = pattern_tensor(FULL_PATTERN, len(ev), bank.device)
    out = {}
    for fam, method in models.items():
        if fam == "single_modality":
            e = method.experts[T1C](h[:, T1C])[1].float()
            loss = weighted_ce(e, y, cw).item()                  # hanya pola yang memuat T1c bermakna; dipakai WCE T1c
        else:
            loss = validation_loss(method, h, center, y, cw)
        prob = method.predict(h, center, c_full)["prob"][:, 1].float().cpu().numpy()
        row = {"L_val": loss, "auc_full": float(auc_rows(yn[None], prob[None])[0])}
        if fam == "proposed":
            prob_p = method.predict(h, center, c_full, "top_p", chosen["top_p"])["prob"][:, 1].float().cpu().numpy()
            row["auc_full_top_p"] = float(auc_rows(yn[None], prob_p[None])[0])
        out[fam] = row
    return out


@torch.no_grad()
def predict_frames(bank: FeatureBank, models: dict, pids: list, candidate, chosen: dict, frames, fams=FAMILIES,
                   run: str = RUN):
    """Prediksi 15 pola dengan format yang sama dengan src.eval.predict (kolom outer = nomor kandidat)."""
    ev = bank.index(pids)
    h, center, y = bank.h()[ev], bank.center[ev], bank.y[ev].cpu().numpy()
    n = len(pids)
    F = lambda pat, out, rule="none", value=np.nan: frame(candidate, pids, run, pat, y, out, rule, value)  # noqa: E731
    for fam in fams:
        method = models[fam]
        if fam == "proposed":
            assert_rule_equivalence(method, h, center)
            for pat in PATTERNS:
                c, w, u = pattern_state(method, h, center, pat)
                frames["proposed"].append(F(pat, rule_output(method, c, w, u)))
                for rule in RULES:
                    frames["proposed"].append(F(pat, rule_output(method, c, w, u, rule, chosen[rule]), rule, chosen[rule]))
        else:
            for pat in PATTERNS:
                if fam == "single_modality" and not pat[T1C]:
                    continue
                frames[fam].append(F(pat, method.predict(h, center, pattern_tensor(pat, n, h.device))))


def save_frames(backbone: str, split_set: str, frames) -> None:
    for name, parts in frames.items():
        p = paths.predictions_file(backbone, split_set, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(parts, ignore_index=True).to_parquet(p, index=False)


def choose(scores: pd.DataFrame, fam: str) -> int:
    d = scores[scores["method"] == fam]
    key = "L_val" if HCFG["selection"] == "loss" else "auc_full"
    best = d.sort_values(key, ascending=(key == "L_val")).iloc[0]
    return int(best["candidate"])


def run(backbone: str, overwrite: bool = False, n_boot: int = CFG["eval"]["n_bootstrap"]) -> dict:
    splits = load_splits()
    require_final_splits(splits)
    hs = splits["holdout"]
    bank = FeatureBank(backbone, get_device())
    tr, va = bank.index(hs["train"]), bank.index(hs["val"])
    print(f"holdout: train {len(hs['train'])}, val {len(hs['val'])}, test {len(hs['test'])} pasien")

    cands, rows, val_frames = {}, [], defaultdict(list)
    for o in OUTER_FOLDS:
        cands[o] = fit_candidate(bank, tr, backbone, o, overwrite)
        chosen = cands[o]["settings"]["operating_points"]
        for fam, sc in val_scores(bank, cands[o]["models"], tr, va, chosen).items():
            rows.append({"method": fam, "candidate": o, "config": cands[o]["settings"]["methods"].get(fam, {})
                         .get("name", fam), **sc})
        predict_frames(bank, cands[o]["models"], hs["val"], o, chosen, val_frames)
    save_frames(backbone, "holdout_val", val_frames)
    scores = pd.DataFrame(rows)

    picked = {fam: choose(scores, fam) for fam in FAMILIES}          # SEBELUM test disentuh
    res = paths.results_dir(backbone, "holdout_check")
    res.mkdir(parents=True, exist_ok=True)
    scores.assign(picked=[picked[f] == c for f, c in zip(scores["method"], scores["candidate"])]) \
          .to_csv(res / "selection.csv", index=False)
    summary = {"created": now(), "backbone": backbone, "selection": HCFG["selection"],
               "n": {k: len(hs[k]) for k in ("train", "val", "test")}, "picked": picked,
               "picked_settings": {fam: _settings_json(cands[picked[fam]]["settings"], fam) for fam in FAMILIES},
               "note": "kandidat = konfigurasi nested CV; dipilih di val; test dievaluasi sekali, pendukung"}
    save_json(summary, res / "selection.json")

    test_frames = defaultdict(list)
    for fam in FAMILIES:
        o = picked[fam]
        predict_frames(bank, cands[o]["models"], hs["test"], o, cands[o]["settings"]["operating_points"],
                       test_frames, fams=(fam,))
    save_frames(backbone, "holdout_test", test_frames)

    methods = FAMILIES
    by_pattern, full, mean15, _ = performance_tables(backbone, "holdout_test", methods)
    full.to_csv(res / "performance_full.csv", index=False)
    mean15.to_csv(res / "performance_mean15.csv", index=False)
    by_pattern.to_csv(res / "performance_by_pattern.csv", index=False)
    from src.eval.patterns import load_main
    ni = noninferiority(load_main(backbone, "holdout_test", methods), "holdout_test", n_boot)
    ni.to_csv(res / "bootstrap.csv", index=False)
    return {"scores": scores, "picked": picked, "full": full, "mean15": mean15, "bootstrap": ni, "summary": summary}


def _settings_json(st: dict, fam: str) -> dict:
    out = {"stage2_epochs": dict(zip(MODALITIES, st["stage2_epochs"]))}
    if fam in st["methods"]:
        m = st["methods"][fam]
        out.update({"name": m["name"], "hp": asdict(m["hp"]), "epochs": m["epochs"]})
    if fam == "proposed":
        out["operating_points"] = st["operating_points"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--n-boot", type=int, default=CFG["eval"]["n_bootstrap"])
    args = ap.parse_args(argv)
    out = run(args.backbone, args.overwrite, args.n_boot)
    print("\n== pemilihan kandidat di val ==")
    print(out["scores"].round(4).to_string(index=False))
    print("terpilih:", out["picked"])
    cols = ["label", "auc", "auc_low", "auc_high", "macro_f1", "balanced_accuracy", "mean_experts"]
    print("\n== test, kondisi lengkap ==")
    print(out["full"][cols].round(4).to_string(index=False))
    b = out["bootstrap"]
    print("\n== non-inferiority Top-p, kondisi lengkap ==")
    print(b[(b["rule"] == "top_p") & (b["condition"] == "full")].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
