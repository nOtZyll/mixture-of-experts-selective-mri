"""Gambar untuk naskah: matriks spesialisasi, kurva aturan keputusan (inner CV dan pasien uji).

Output: outputs/figures/{backbone}/
  specialization.png    matriks AUC Tahap 2 dari prediksi out-of-fold inner CV, rata-rata kelima outer fold
  curve_cv.png          AUC inner CV terhadap rata-rata jumlah expert per outer fold (dasar nilai operasional)
  curve_test.png        hal yang sama pada pasien uji gabungan (rata-rata 15 pola dan kondisi lengkap)
  training_curves_*.png kurva loss Tahap 2 dan Tahap 3 (lihat src/eval/training_curves.py)

Jalankan:  python -m src.eval.figures --backbone dinov2_vitb14
"""
import argparse
import sys

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402  (tanpa pyplot: tidak mengubah backend notebook)

from src import paths  # noqa: E402
from src.common import load_json  # noqa: E402
from src.config import BACKBONES, MODALITIES, OUTER_FOLDS  # noqa: E402
from src.viz import INK, INK2, RULE_COLOR, RULE_LABEL, RULE_MARKER, SEQ, SURFACE  # noqa: E402
from src.viz import style as _style  # noqa: E402


def specialization(backbone, out):
    infos = [load_json(paths.specialization_json(backbone, o)) for o in OUTER_FOLDS]
    A = np.mean([np.array(i["auc_matrix"]) for i in infos], axis=0)
    fig = Figure(figsize=(4.6, 4))
    ax = fig.subplots()
    im = ax.imshow(A, cmap=SEQ)
    ax.set_xticks(range(len(MODALITIES)), [f"input {m}" for m in MODALITIES], rotation=30, ha="right")
    ax.set_yticks(range(len(MODALITIES)), [f"expert {m}" for m in MODALITIES])
    thresh = A.min() + 0.6 * (A.max() - A.min())
    for i in range(len(MODALITIES)):
        for j in range(len(MODALITIES)):
            ax.text(j, i, f"{A[i, j]:.3f}", ha="center", va="center", fontsize=9,
                    color="white" if A[i, j] > thresh else INK, fontweight="bold" if i == j else "normal")
    fig.colorbar(im, ax=ax, label="AUC out-of-fold inner CV")
    ax.set_title(f"Matriks spesialisasi (rata-rata {len(infos)} outer fold)", color=INK)
    fig.tight_layout()
    fig.savefig(out / "specialization.png", dpi=200)


def _curve(ax, x, y, rule, chosen=None):
    ax.plot(x, y, color=RULE_COLOR[rule], linewidth=2, marker=RULE_MARKER[rule], markersize=4, label=RULE_LABEL[rule])
    if chosen is not None:
        ax.scatter([chosen[0]], [chosen[1]], s=90, facecolor=RULE_COLOR[rule], edgecolor=SURFACE, linewidth=2, zorder=5)


def curve_cv(backbone, out):
    ops = [load_json(paths.operating_points_json(backbone, o)) for o in OUTER_FOLDS]
    fig = Figure(figsize=(4 * len(ops), 3.8))
    axes = np.atleast_1d(fig.subplots(1, len(ops), sharey=True))
    for ax, op in zip(axes, ops):
        _style(ax)
        for rule in RULE_COLOR:
            c = op["curves"][rule]
            i = c["values"].index(op["chosen"][rule])
            _curve(ax, c["mean_experts"], c["auc"], rule, (c["mean_experts"][i], c["auc"][i]))
        ref = op["reference_auc"]
        ax.axhline(ref, color=INK2, linewidth=1, linestyle="--")
        ax.axhline(ref - op["margin"], color=INK2, linewidth=1, linestyle=":")
        ax.set_title(f"outer {op['outer']} · {op['config'].replace('proposed_', '')}", color=INK)
        ax.set_xlabel("Rata-rata jumlah expert (15 pola)", color=INK)
    axes[0].set_ylabel("AUC inner CV (rata-rata 15 pola)", color=INK)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Aturan keputusan pada inner CV (titik = nilai operasional)", color=INK)
    fig.tight_layout()
    fig.savefig(out / "curve_cv.png", dpi=200)


def curve_test(backbone, out):
    """Grid aturan keputusan pada konfigurasi terpilih tiap outer fold (prediksi 'proposed_sweep'); titik besar =
    hasil nilai operasional yang benar-benar dipakai (tiap outer fold memakai nilainya sendiri)."""
    res = paths.results_dir(backbone, "test")
    df = pd.read_csv(res / "curve.csv")
    df = df[df["method"] == "proposed_sweep"]
    if df.empty:
        raise ValueError(f"curve.csv tidak memuat method 'proposed_sweep': {sorted(df['method'].unique())}")
    perf = {c: pd.read_csv(res / f"performance_{c}.csv").set_index("label") for c in ("mean15", "full")}
    fig = Figure(figsize=(11, 4.2))
    axes = fig.subplots(1, 2)
    for ax, cond, title in zip(axes, ("mean15", "full"), ("Rata-rata 15 pola", "Keempat modalitas tersedia")):
        _style(ax)
        for rule in RULE_COLOR:
            d = df[(df["condition"] == cond) & (df["rule"] == rule)].sort_values("mean_experts")
            op = perf[cond].loc[f"proposed_{rule}"]
            _curve(ax, d["mean_experts"], d["auc"], rule, (op["mean_experts"], op["auc"]))
        ax.set_title(title, color=INK)
        ax.set_xlabel("Rata-rata jumlah expert yang dijalankan", color=INK)
    axes[0].set_ylabel("AUC pasien uji (kelima outer fold)", color=INK)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "curve_test.png", dpi=200)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    args = ap.parse_args(argv)
    out = paths.figures_dir(args.backbone)
    out.mkdir(parents=True, exist_ok=True)
    last = OUTER_FOLDS[-1]
    for name, fn, need in (("specialization", specialization, paths.specialization_json(args.backbone, last)),
                           ("curve_cv", curve_cv, paths.operating_points_json(args.backbone, last)),
                           ("curve_test", curve_test, paths.results_dir(args.backbone, "test") / "curve.csv")):
        if need.exists():
            fn(args.backbone, out)
            print(f"{name}.png")
        else:
            print(f"{name}: dilewati, {need} belum ada")
    print(f"tersimpan di {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
