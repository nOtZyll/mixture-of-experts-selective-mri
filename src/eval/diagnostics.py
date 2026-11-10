"""§16 Diagnostik router (RQ1), pada prediksi pasien uji kelima outer fold (gabungan).

Output: outputs/results/{backbone}/test/
  diagnostics_full.csv          kondisi lengkap: H̄/ln4, H(w̄)/ln4, SD w_i, Spearman(w_i, margin_i)
  diagnostics_by_pattern.csv    rata-rata bobot per pola; entropy ternormalisasi ln|A|
  diagnostics_by_outer.csv      per outer fold (model refit): konfigurasi, modalitas dominan dan porsinya, SD bobot
  expert_count_hist.csv         sebaran |S| pada nilai operasional (metode yang diusulkan)

margin_i = p_i(y) - p_i(1 - y) memakai label sebenarnya: pasca-hoc, tidak tersedia saat inference.
Jalankan:  python -m src.eval.diagnostics --backbone dinov2_vitb14
"""
import argparse
import math
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import paths
from src.common import FULL_PATTERN, pattern_str
from src.config import BACKBONES, M, MODALITIES
from src.eval.metrics import S_COLS, W_COLS, load_predictions
from src.eval.patterns import SET, load_main
from src.models.checkpoints import selected_config
from src.models.methods import PROPOSED_CONFIGS

DIAG_METHODS = PROPOSED_CONFIGS + ("proposed", "post_expert_gating", "static_weight_gating")
FULL = pattern_str(FULL_PATTERN)
EPS = 1e-12


def entropy_rows(W: np.ndarray, C: np.ndarray) -> np.ndarray:
    return -(W * np.log(np.clip(W, EPS, None)) * C).sum(1)


def full_condition(df: pd.DataFrame, experts: pd.DataFrame) -> pd.DataFrame:
    ex = experts.set_index("pid")
    rows = []
    for method, g in df[df["pattern"] == FULL].groupby("method"):
        W = g[W_COLS].to_numpy()
        wbar = W.mean(0)
        row = {"method": method,
               "H_bar_norm": entropy_rows(W, np.ones_like(W)).mean() / math.log(M),
               "H_wbar_norm": float(-(wbar * np.log(np.clip(wbar, EPS, None))).sum() / math.log(M))}
        e = ex.loc[g["pid"]]
        y = g["y"].to_numpy()
        for i, m in enumerate(MODALITIES):
            p1 = e[f"prob1_{m}"].to_numpy()
            margin = 2 * np.where(y == 1, p1, 1 - p1) - 1               # p_i(y) - p_i(1 - y)
            row[f"mean_w_{m}"] = W[:, i].mean()
            row[f"sd_w_{m}"] = W[:, i].std(ddof=1)
            row[f"spearman_w_margin_{m}"] = spearmanr(W[:, i], margin).statistic if W[:, i].std() > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def by_pattern(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, pat), g in df.groupby(["method", "pattern"]):
        C = np.array([[int(ch) for ch in pat]] * len(g), dtype=float)
        W = g[W_COLS].to_numpy()
        n_av = int(C[0].sum())
        row = {"method": method, "pattern": pat,
               "H_bar_norm": entropy_rows(W, C).mean() / math.log(n_av) if n_av > 1 else np.nan}
        row.update({f"mean_w_{m}": W[:, i].mean() for i, m in enumerate(MODALITIES)})
        rows.append(row)
    return pd.DataFrame(rows)


def by_outer(backbone: str, df: pd.DataFrame) -> pd.DataFrame:
    """Metode yang diusulkan, kondisi lengkap: apakah router model refit tiap outer fold memusat ke satu modalitas?"""
    rows = []
    d = df[(df["method"] == "proposed") & (df["pattern"] == FULL)]
    for o, g in d.groupby("outer"):
        W = g[W_COLS].to_numpy()
        am = np.bincount(W.argmax(1), minlength=M)
        dom = int(am.argmax())
        rows.append({"outer": int(o), "config": selected_config(backbone, int(o)), "n": len(g),
                     "dominant": MODALITIES[dom], "frac_dominant": am[dom] / len(g),
                     **{f"mean_w_{m}": W[:, i].mean() for i, m in enumerate(MODALITIES)},
                     "sd_w_mean": W.std(0, ddof=1).mean()})
    return pd.DataFrame(rows)


def expert_count_hist(prop: pd.DataFrame) -> pd.DataFrame:
    d = prop[prop["rule"] != "none"].copy()
    d["n_experts"] = d[S_COLS].sum(1)
    rows = []
    for cond, sub in (("full", d[d["pattern"] == FULL]), ("all_patterns", d)):
        for rule, g in sub.groupby("rule"):
            frac = g["n_experts"].value_counts(normalize=True)
            rows.append({"condition": cond, "rule": rule,
                         **{f"frac_{k}": float(frac.get(k, 0.0)) for k in range(1, M + 1)},
                         "mean_experts": g["n_experts"].mean()})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    args = ap.parse_args(argv)

    df = pd.concat([load_predictions(args.backbone, SET, m) for m in DIAG_METHODS], ignore_index=True)
    df = df[df["rule"] == "none"]
    experts = load_predictions(args.backbone, SET, "experts")
    res = paths.results_dir(args.backbone, SET)
    res.mkdir(parents=True, exist_ok=True)

    full = full_condition(df, experts)
    full.to_csv(res / "diagnostics_full.csv", index=False)
    by_pattern(df).to_csv(res / "diagnostics_by_pattern.csv", index=False)
    outer = by_outer(args.backbone, df)
    outer.to_csv(res / "diagnostics_by_outer.csv", index=False)
    main_df = load_main(args.backbone)
    expert_count_hist(main_df[main_df["method"] == "proposed"]).to_csv(res / "expert_count_hist.csv", index=False)

    cols = ["method", "H_bar_norm", "H_wbar_norm"] + [f"sd_w_{m}" for m in MODALITIES]
    print(full[cols].round(4).to_string(index=False))
    print("\nper outer fold (metode yang diusulkan, model refit):")
    print(outer[["outer", "config", "dominant", "frac_dominant", "sd_w_mean"]].round(3).to_string(index=False))
    print(f"tersimpan di {res}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
