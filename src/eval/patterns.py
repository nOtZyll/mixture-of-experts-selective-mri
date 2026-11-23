"""§13.3-13.4 Tabel performa per pola ketersediaan, rata-rata 15 pola, kondisi lengkap, AUC tiap expert.

Hasil utama = prediksi pasien uji kelima outer fold, digabung (seluruh pasien, masing-masing tepat sekali, oleh
model yang tidak pernah melihatnya). Rincian per outer fold menunjukkan variasi antar-model.

Output: outputs/results/{backbone}/test/
  performance_by_pattern.csv   metode × aturan × pola (titik + IK 95% AUC)
  performance_full.csv         kondisi lengkap (pola 1111)
  performance_mean15.csv       rata-rata atas pola (Single-Modality: 8 pola yang memuat T1c)
  performance_full_by_outer.csv  kondisi lengkap per outer fold (tanpa IK)
  expert_auc.csv               AUC tiap expert Tahap 2 pada modalitasnya sendiri (RQ2)
  curve.csv                    kurva AUC terhadap rata-rata jumlah expert, seluruh grid

Jalankan:  python -m src.eval.patterns --backbone dinov2_vitb14
"""
import argparse
import sys

import pandas as pd

from src import paths
from src.common import FULL_PATTERN, pattern_str
from src.config import BACKBONES, MODALITIES
from src.eval.metrics import auc_ci, bootstrap_idx, group_metrics, load_predictions, mean_over_patterns
from src.models.methods import COMPARATORS, PROPOSED_CONFIGS

MAIN_METHODS = ("proposed",) + PROPOSED_CONFIGS + COMPARATORS
FULL = pattern_str(FULL_PATTERN)
SET = "test"


def label(method: str, rule: str) -> str:
    """Nama baris tabel. proposed + rule 'none' = Pre-Execution Gating (setara p = 1.0)."""
    if method == "proposed":
        return "pre_execution_gating" if rule == "none" else f"proposed_{rule}"
    return method if rule == "none" else f"{method}_{rule}"


def load_main(backbone: str, split_set: str = SET, methods=MAIN_METHODS) -> pd.DataFrame:
    df = pd.concat([load_predictions(backbone, split_set, m) for m in methods], ignore_index=True)
    df["label"] = [label(m, r) for m, r in zip(df["method"], df["rule"])]
    return df


def performance_tables(backbone: str, split_set: str = SET, methods=MAIN_METHODS):
    df = load_main(backbone, split_set, methods)
    by_pattern = group_metrics(df, ["label", "method", "rule", "pattern"])
    full = by_pattern[by_pattern["pattern"] == FULL].drop(columns="pattern")
    mean15 = mean_over_patterns(df, ["label", "method", "rule"])
    by_outer = group_metrics(df[df["pattern"] == FULL], ["label", "method", "rule", "outer"], ci=False)
    return by_pattern, full, mean15, by_outer


def expert_auc(backbone: str) -> pd.DataFrame:
    df = load_predictions(backbone, SET, "experts")
    y = df["y"].to_numpy()
    idx = bootstrap_idx(len(y))
    rows = []
    for m in MODALITIES:
        auc, lo, hi = auc_ci(y, df[f"prob1_{m}"].to_numpy()[None], idx)
        rows.append({"expert": m, "auc": auc, "auc_low": lo, "auc_high": hi})
    return pd.DataFrame(rows)


def curves(backbone: str) -> pd.DataFrame:
    out = []
    for m in ("proposed",) + PROPOSED_CONFIGS:
        df = load_predictions(backbone, SET, f"{m}_sweep")
        out.append(mean_over_patterns(df, ["method", "rule", "value"], ci=False).assign(condition="mean15"))
        full = group_metrics(df[df["pattern"] == FULL], ["method", "rule", "value"], ci=False)
        out.append(full.assign(condition="full"))
    return pd.concat(out, ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    args = ap.parse_args(argv)

    res = paths.results_dir(args.backbone, SET)
    res.mkdir(parents=True, exist_ok=True)
    by_pattern, full, mean15, by_outer = performance_tables(args.backbone)
    by_pattern.to_csv(res / "performance_by_pattern.csv", index=False)
    full.to_csv(res / "performance_full.csv", index=False)
    mean15.to_csv(res / "performance_mean15.csv", index=False)
    by_outer.to_csv(res / "performance_full_by_outer.csv", index=False)
    expert_auc(args.backbone).to_csv(res / "expert_auc.csv", index=False)
    curves(args.backbone).to_csv(res / "curve.csv", index=False)

    cols = ["label", "auc", "auc_low", "auc_high", "macro_f1", "balanced_accuracy", "mean_experts"]
    print(f"== {full['n'].max()} pasien uji (kelima outer fold): kondisi lengkap ==")
    print(full[cols].round(4).to_string(index=False))
    print("\n== rata-rata pola ==")
    print(mean15[cols + ["n_patterns"]].round(4).to_string(index=False))
    print("\n== AUC kondisi lengkap per outer fold ==")
    print(by_outer.pivot_table(index="label", columns="outer", values="auc").round(3).to_string())
    print(f"\ntersimpan di {res}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
