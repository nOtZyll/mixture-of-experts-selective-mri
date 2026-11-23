"""§12.2-12.3 Pemeriksaan kebenaran aturan keputusan dan pemilihan nilai operasional dari prediksi
OUT-OF-FOLD inner CV, terpisah untuk setiap outer fold, memakai konfigurasi terpilih outer fold itu.

  AUC_cv(v)  = rata-rata atas 15 pola dari AUC prediksi out-of-fold gabungan (seluruh pasien dev outer fold)
  E|S|_cv(v) = rata-rata atas 15 pola dari rata-rata jumlah expert
  pilih v dengan E|S|_cv terkecil yang memenuhi AUC_cv(v) >= AUC_cv(acuan) - margin (operating_point.auc_margin);
  seri -> AUC lebih tinggi
  acuan = seluruh expert tersedia dijalankan (p = 1.0)

Input : outputs/predictions/{backbone}/inner/proposed.parquet dan proposed_sweep.parquet
Output: outputs/operating_points/{backbone}/outer{o}.json  -- WAJIB ada sebelum prediksi test dibuat.
Jalankan:  python -m src.eval.operating_point --backbone dinov2_vitb14 [--outer 0 1]
"""
import argparse
import sys

import numpy as np
import torch

from src import paths
from src.common import PATTERNS, now, pattern_str, pattern_tensor, save_json
from src.config import BACKBONES, CFG, OUTER_FOLDS, parse_outer
from src.inference.decision_rules import REFERENCE_VALUE, RULES, grid, select


@torch.no_grad()
def pattern_state(method, h, center, pat):
    """Bobot dan feature expert untuk satu pola; dihitung sekali lalu dipakai semua nilai aturan."""
    c = pattern_tensor(pat, h.shape[0], h.device)
    return c, method.route(center, c), method.expert_features(h, c)


@torch.no_grad()
def rule_output(method, c, w, u, rule=None, value=None) -> dict:
    S = c.bool() if rule is None else select(rule, w, c, value)
    prob = torch.softmax(method.combine(u, w, S).float(), -1)
    return {"prob": prob, "w": w, "S": S}


@torch.no_grad()
def assert_rule_equivalence(method, h, center, atol: float = 1e-5) -> None:
    """§12.2: p = 1.0, k = 4, threshold 0 identik dengan menjalankan seluruh expert, untuk ke-15 pola."""
    for pat in PATTERNS:
        c, w, u = pattern_state(method, h, center, pat)
        dense = rule_output(method, c, w, u)["prob"]
        for rule, v in REFERENCE_VALUE.items():
            out = rule_output(method, c, w, u, rule, v)
            assert not (out["S"] & (c == 0)).any(), f"{rule}={v} pola {pattern_str(pat)}: memilih modalitas hilang"
            assert torch.allclose(out["prob"], dense, atol=atol), f"{rule}={v} pola {pattern_str(pat)}: prob berbeda"


def choose(values, auc, size, ref_auc, margin):
    ok = [i for i in range(len(values)) if auc[i] >= ref_auc - margin - 1e-12]
    best = min(ok, key=lambda i: (round(size[i], 9), -auc[i]))
    return values[best]


def test_outers_predicted(backbone: str) -> set:
    """Outer fold yang pasien ujinya sudah diprediksi."""
    p = paths.predictions_file(backbone, "test", "proposed")
    if not p.exists():
        return set()
    import pandas as pd
    return set(pd.read_parquet(p, columns=["outer"])["outer"].unique().tolist())


def _inner(backbone: str, method: str, outer: int):
    from src.eval.metrics import load_predictions
    d = load_predictions(backbone, paths.inner_set(outer), method)
    return d[d["outer"].astype(str) == str(outer)]


def curves_from_inner(backbone: str, outer: int) -> dict:
    """AUC dan |S| per (aturan, nilai, pola) dari prediksi out-of-fold inner CV gabungan satu outer fold."""
    from src.eval.metrics import S_COLS, auc_rows

    dense = _inner(backbone, "proposed", outer).query("rule == 'none'")
    sweep = _inner(backbone, "proposed_sweep", outer)
    pats = [pattern_str(p) for p in PATTERNS]

    def auc_of(d):
        return float(auc_rows(d["y"].to_numpy()[None], d["prob1"].to_numpy()[None])[0])

    dense_auc = np.array([auc_of(dense[dense["pattern"] == p]) for p in pats])
    out = {"patterns": pats, "dense_auc": dense_auc}
    sweep = sweep.assign(n_exp=sweep[S_COLS].sum(axis=1))
    for r in RULES:
        values = grid(r)
        A = np.zeros((len(values), len(pats)))
        Z = np.zeros_like(A)
        d_r = sweep[sweep["rule"] == r]
        for vi, v in enumerate(values):
            d_v = d_r[np.isclose(d_r["value"], v)]
            for pi, p in enumerate(pats):
                d = d_v[d_v["pattern"] == p]
                A[vi, pi], Z[vi, pi] = auc_of(d), d["n_exp"].mean()
        out[r] = {"values": values, "auc": A, "size": Z}
    return out


def router_adaptivity(backbone: str, outer: int) -> dict:
    """Apakah router benar-benar memilih per pasien? (inner CV out-of-fold satu outer fold, keempat modalitas)

    sd_within         rata-rata (atas run) SD bobot antarpasien di dalam satu run; ~0 = bobot konstan
    frac_switch       porsi pasien yang modalitas bobot terbesarnya berbeda dari pilihan dominan run itu
    spearman_heldout  rata-rata (atas run dan modalitas) Spearman dalam-run antara log bobot relatif dan
                      keunggulan relatif expert (log p_i(y) dikurangi rata-rata pasien itu) pada pasien
                      out-of-fold; ~0 = preferensi per pasien tidak menggeneralisasi
    auc_top1_*        AUC Top-1 adaptif (top_k = 1), kondisi lengkap dan rata-rata 15 pola
    auc_fixed         AUC modalitas tunggal terbaik lewat MODEL YANG SAMA (pola satu modalitas), pembanding
                      "urutan modalitas tetap"; diff_top1_fixed + IK 95% bootstrap berpasangan
    auc_best_single   AUC expert Tahap 2 terbaik dengan head-nya sendiri (informasi)
    per_run           rincian per inner fold; keunggulan yang hanya muncul di satu fold terlihat di sini
    """
    import warnings

    from scipy.stats import spearmanr

    from src.config import MODALITIES
    from src.eval.metrics import W_COLS, auc_rows, bootstrap_idx

    M_ = len(MODALITIES)

    def auc_of(y, p):
        return float(auc_rows(np.asarray(y)[None], np.asarray(p)[None])[0])

    key = ["run", "pid"]
    full = pattern_str((1,) * M_)
    dense = _inner(backbone, "proposed", outer).query("rule == 'none'")
    d = dense[dense["pattern"] == full].sort_values(key).reset_index(drop=True)
    sweep = _inner(backbone, "proposed_sweep", outer)
    top1 = sweep[(sweep["rule"] == "top_k") & np.isclose(sweep["value"], 1)]
    t1 = top1[top1["pattern"] == full].sort_values(key).reset_index(drop=True)
    fixed = {m: dense[dense["pattern"] == pattern_str(tuple(int(j == i) for j in range(M_)))]
             .sort_values(key).reset_index(drop=True) for i, m in enumerate(MODALITIES)}
    ex = _inner(backbone, "experts", outer).sort_values(key).reset_index(drop=True)
    for other in (t1, ex, *fixed.values()):
        assert (other["pid"].to_numpy() == d["pid"].to_numpy()).all(), "urutan pasien prediksi inner berbeda"
    y = d["y"].to_numpy()

    auc_fixed = {m: auc_of(y, f["prob1"]) for m, f in fixed.items()}
    fixed_m = max(auc_fixed, key=auc_fixed.get)
    p_top1, p_fixed = t1["prob1"].to_numpy(), fixed[fixed_m]["prob1"].to_numpy()
    idx = bootstrap_idx(len(y))
    diff_b = auc_rows(y[idx], p_top1[idx]) - auc_rows(y[idx], p_fixed[idx])

    p_y = np.stack([np.where(y == 1, ex[f"prob1_{m}"], 1 - ex[f"prob1_{m}"]) for m in MODALITIES], 1)
    rel = np.log(np.clip(p_y, 1e-7, 1))
    rel -= rel.mean(1, keepdims=True)
    lw = np.log(np.clip(d[W_COLS].to_numpy(), 1e-9, 1))
    lw -= lw.mean(1, keepdims=True)
    per_run = []
    for run, g in d.groupby("run"):
        i = g.index.to_numpy()
        am = g[W_COLS].to_numpy().argmax(1)
        dom = int(np.bincount(am, minlength=M_).argmax())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rho = np.nanmean([spearmanr(lw[i, j], rel[i, j]).statistic for j in range(M_)])
        per_run.append({"run": run, "dominant": MODALITIES[dom], "frac_switch": float(np.mean(am != dom)),
                        "sd_w": float(g[W_COLS].std().mean()), "spearman_heldout": float(rho),
                        "auc_top1": auc_of(y[i], p_top1[i]), "auc_fixed": auc_of(y[i], p_fixed[i])})

    single = {m: auc_of(y, ex[f"prob1_{m}"]) for m in MODALITIES}
    best = max(single, key=single.get)
    return {"sd_within": float(np.mean([r["sd_w"] for r in per_run])),
            "frac_switch": float(np.mean([r["frac_switch"] for r in per_run])),
            "spearman_heldout": float(np.mean([r["spearman_heldout"] for r in per_run])),
            "auc_top1_full": auc_of(y, p_top1),
            "auc_top1_mean15": float(np.mean([auc_of(g["y"], g["prob1"]) for _, g in top1.groupby("pattern")])),
            "auc_dense_full": auc_of(y, d["prob1"]),
            "fixed_modality": fixed_m, "auc_fixed": auc_fixed[fixed_m], "auc_fixed_single": auc_fixed,
            "diff_top1_fixed": auc_of(y, p_top1) - auc_fixed[fixed_m],
            "diff_top1_fixed_ci": [float(x) for x in np.nanpercentile(diff_b, [2.5, 97.5])],
            "best_single_modality": best, "auc_best_single": single[best], "auc_single": single,
            "per_run": per_run}


def choose_outer(backbone: str, outer: int) -> dict:
    from src.models.checkpoints import selected_config
    margin = CFG["operating_point"]["auc_margin"]
    cv = curves_from_inner(backbone, outer)
    ref_auc = float(cv["dense_auc"].mean())
    result = {"created": now(), "backbone": backbone, "outer": outer, "set": "inner_oof",
              "config": selected_config(backbone, outer), "margin": margin, "patterns": cv["patterns"],
              "reference_auc": ref_auc, "reference_auc_per_pattern": cv["dense_auc"].tolist(), "chosen": {},
              "curves": {}}
    for r in RULES:
        values = cv[r]["values"]
        auc, size = cv[r]["auc"].mean(axis=1), cv[r]["size"].mean(axis=1)
        v = choose(values, auc, size, ref_auc, margin)
        result["chosen"][r] = v
        result["curves"][r] = {"values": values, "auc": auc.tolist(), "mean_experts": size.tolist(),
                               "auc_per_pattern": cv[r]["auc"].tolist(), "size_per_pattern": cv[r]["size"].tolist()}
        i = values.index(v)
        print(f"{backbone} outer{outer} ({result['config']}) {r:<9} = {v:<5}  AUC_cv {auc[i]:.3f} "
              f"(acuan {ref_auc:.3f})  E|S| {size[i]:.2f}")
    ad = router_adaptivity(backbone, outer)
    result["router_adaptivity"] = ad
    lo, hi = ad["diff_top1_fixed_ci"]
    print(f"  adaptivitas router: SD bobot dalam run {ad['sd_within']:.3f}, pasien beralih modalitas "
          f"{ad['frac_switch']:.1%}, Spearman out-of-fold {ad['spearman_heldout']:.2f}; Top-1 lengkap "
          f"{ad['auc_top1_full']:.3f} vs {ad['fixed_modality']} tetap {ad['auc_fixed']:.3f} "
          f"({ad['diff_top1_fixed']:+.3f} [{lo:+.3f}, {hi:+.3f}])")
    if ad["sd_within"] < 0.01:
        print("  PERINGATAN: bobot router hampir konstan antarpasien (tidak adaptif).")
    save_json(result, paths.operating_points_json(backbone, outer))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--outer", nargs="+", type=parse_outer, default=list(OUTER_FOLDS), help="0..4 atau full")
    ap.add_argument("--force", action="store_true", help="tulis ulang walau prediksi test sudah ada")
    args = ap.parse_args(argv)

    done = test_outers_predicted(args.backbone) & set(args.outer)
    if done and not args.force:
        raise SystemExit(f"Prediksi test outer fold {sorted(done)} untuk {args.backbone} sudah ada. Nilai operasional "
                         "harus dipilih SEBELUM pasien uji dievaluasi; hapus prediksi itu dulu atau pakai --force.")
    for o in args.outer:
        choose_outer(args.backbone, o)
    print(f"tersimpan di {paths.operating_points_json(args.backbone, 0).parent}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
