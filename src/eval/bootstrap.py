"""§15 Bootstrap non-inferiority (Pers. 2.44-2.46), pasien sebagai unit resampling.

Perbandingan utama: metode yang diusulkan (Top-p pada nilai operasional) terhadap Concatenation Fusion,
Post-Expert Gating, dan Static-Weight Gating, pada pasien uji kelima outer fold (gabungan, seluruh pasien),
kondisi keempat modalitas tersedia. Rata-rata 15 pola: pendukung. Top-k dan threshold: eksploratif.

Per pola (pendukung, RQ1 "ketika sebagian modalitas tidak tersedia"): selisih AUC berpasangan Top-p terhadap
ketiga pembanding pada setiap pola, ditambah rata-rata 7 pola tanpa T1c dan 8 pola dengan T1c. Resample pasien
sama dengan uji utama. Tanpa koreksi perbandingan berganda; dibaca sebagai pola keseluruhan, bukan 45 uji terpisah.

Output: outputs/results/{backbone}/test/bootstrap.csv, bootstrap_by_pattern.csv
Jalankan:  python -m src.eval.bootstrap --backbone dinov2_vitb14
"""
import argparse
import sys

import numpy as np
import pandas as pd

from src import paths
from src.common import FULL_PATTERN, PATTERNS, pattern_str
from src.config import BACKBONES, CFG, T1C
from src.eval.metrics import auc_rows, bootstrap_idx
from src.eval.patterns import SET, load_main

COMPARED = ("concat_fusion", "post_expert_gating", "static_weight_gating")
RULES = ("top_p", "top_k", "threshold")
FULL = pattern_str(FULL_PATTERN)


def prob_matrix(df: pd.DataFrame, pids, patterns) -> np.ndarray:
    """(pola, pasien) prob1 dengan urutan pasien = pids."""
    P = df.pivot_table(index="pid", columns="pattern", values="prob1").reindex(index=pids, columns=patterns)
    assert not P.isna().any().any(), "prediksi tidak lengkap"
    return P.to_numpy().T


def boot_auc(y, P, idx, chunk=500) -> np.ndarray:
    """P: (pola, N). Kembalian (B, pola)."""
    out = []
    for c in range(0, len(idx), chunk):
        ib = idx[c: c + chunk]
        out.append(np.stack([auc_rows(y[ib], P[p][ib]) for p in range(P.shape[0])], -1))
    return np.concatenate(out)


def bootstrap_all(df: pd.DataFrame, n_boot: int) -> dict:
    """AUC teramati dan bootstrap (resample pasien yang sama) untuk ketiga aturan dan ketiga pembanding.
    df: prediksi gabungan berkolom method, rule, pid, pattern, prob1, y (hasil patterns.load_main).
    Kembalian: pats, N, obs {kunci: (pola,)}, boot {kunci: (B, pola)}."""
    pats = [pattern_str(p) for p in PATTERNS]
    prop = df[df["method"] == "proposed"]
    pids = sorted(prop["pid"].unique())
    y = prop.drop_duplicates("pid").set_index("pid")["y"].loc[pids].to_numpy()
    A = {r: prob_matrix(prop[prop["rule"] == r], pids, pats) for r in RULES}
    B = {m: prob_matrix(df[(df["method"] == m) & (df["rule"] == "none")], pids, pats) for m in COMPARED}
    idx = bootstrap_idx(len(pids), n_boot)
    return {"pats": pats, "N": len(pids), "n_boot": n_boot,
            "boot": {k: boot_auc(y, P, idx) for k, P in {**A, **B}.items()},           # (B, pola)
            "obs": {k: auc_rows(y[None], P) for k, P in {**A, **B}.items()}}           # (pola,)


def noninferiority(df: pd.DataFrame, set_name: str, n_boot: int, bt: dict | None = None) -> pd.DataFrame:
    """Selisih AUC metode yang diusulkan (tiga aturan) terhadap tiap pembanding, IK 95% bootstrap berpasangan."""
    margin = CFG["eval"]["ni_margin"]
    bt = bt or bootstrap_all(df, n_boot)
    pats, boot, obs, N = bt["pats"], bt["boot"], bt["obs"], bt["N"]
    full_i = pats.index(FULL)

    rows = []
    for r in RULES:
        for m in COMPARED:
            for cond in ("full", "mean15"):
                if cond == "full":
                    d_boot, d_obs = boot[r][:, full_i] - boot[m][:, full_i], obs[r][full_i] - obs[m][full_i]
                else:
                    d_boot, d_obs = boot[r].mean(1) - boot[m].mean(1), obs[r].mean() - obs[m].mean()
                lo, hi = np.nanpercentile(d_boot, [2.5, 97.5])
                role = "utama" if (r == "top_p" and cond == "full") else ("pendukung" if r == "top_p" else "eksploratif")
                rows.append({"set": set_name, "rule": r, "comparator": m, "condition": cond,
                             "delta_auc": float(d_obs), "ci_low": lo, "ci_high": hi, "margin": margin,
                             "non_inferior": bool(lo > -margin), "role": role, "n_boot": n_boot, "n_patients": N})
    return pd.DataFrame(rows)


def noninferiority_by_pattern(df: pd.DataFrame, set_name: str, n_boot: int, bt: dict | None = None,
                              rule: str = "top_p") -> pd.DataFrame:
    """Selisih AUC berpasangan aturan `rule` terhadap tiap pembanding pada setiap pola, serta rata-rata
    pola tanpa T1c dan dengan T1c (kolom condition: 'pattern', 'no_t1c', 'with_t1c')."""
    margin = CFG["eval"]["ni_margin"]
    bt = bt or bootstrap_all(df, n_boot)
    pats, boot, obs, N = bt["pats"], bt["boot"], bt["obs"], bt["N"]
    groups = {"no_t1c": [i for i, p in enumerate(pats) if p[T1C] == "0"],
              "with_t1c": [i for i, p in enumerate(pats) if p[T1C] == "1"]}
    rows = []
    for m in COMPARED:
        items = [("pattern", p, [i]) for i, p in enumerate(pats)] + [(g, g, ix) for g, ix in groups.items()]
        for cond, pat, ix in items:
            d_boot = boot[rule][:, ix].mean(1) - boot[m][:, ix].mean(1)
            d_obs = obs[rule][ix].mean() - obs[m][ix].mean()
            lo, hi = np.nanpercentile(d_boot, [2.5, 97.5])
            rows.append({"set": set_name, "rule": rule, "comparator": m, "condition": cond, "pattern": pat,
                         "n_available": pat.count("1") if cond == "pattern" else np.nan, "n_patterns": len(ix),
                         "auc_proposed": float(obs[rule][ix].mean()), "auc_comparator": float(obs[m][ix].mean()),
                         "delta_auc": float(d_obs), "ci_low": lo, "ci_high": hi, "margin": margin,
                         "non_inferior": bool(lo > -margin), "ci_below_zero": bool(hi < 0),
                         "n_boot": n_boot, "n_patients": N})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--n-boot", type=int, default=CFG["eval"]["n_bootstrap"])
    args = ap.parse_args(argv)

    df = load_main(args.backbone)
    bt = bootstrap_all(df, args.n_boot)
    out = noninferiority(df, SET, args.n_boot, bt)
    by_pat = noninferiority_by_pattern(df, SET, args.n_boot, bt)
    res = paths.results_dir(args.backbone, SET)
    res.mkdir(parents=True, exist_ok=True)
    out.to_csv(res / "bootstrap.csv", index=False)
    by_pat.to_csv(res / "bootstrap_by_pattern.csv", index=False)
    print(out.round(4).to_string(index=False))
    g = by_pat[by_pat["condition"] != "pattern"]
    print(g[["comparator", "condition", "delta_auc", "ci_low", "ci_high", "non_inferior"]].round(4).to_string(index=False))
    print(f"tersimpan: {res / 'bootstrap.csv'}, {res / 'bootstrap_by_pattern.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
