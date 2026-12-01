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
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402
from src.viz import (INK, INK2, NASKAH_DPI, NASKAH_W, RULE_COLOR, RULE_LABEL_NASKAH as RULE_LABEL,  # noqa: E402
                     RULE_MARKER, SEQ, it, koma, naskah, sumbu_koma)


def specialization(backbone, out):
    """Matriks AUC Tahap 2 (rata-rata kelima outer fold), gaya naskah."""
    infos = [load_json(paths.specialization_json(backbone, o)) for o in OUTER_FOLDS]
    A = np.mean([np.array(i["auc_matrix"]) for i in infos], axis=0)
    with naskah():
        fig = Figure(figsize=(3.6, 2.9))
        ax = fig.subplots()
        im = ax.imshow(A, cmap=SEQ, vmin=0.55, vmax=0.90)
        ax.set_xticks(range(len(MODALITIES)), MODALITIES)
        ax.set_yticks(range(len(MODALITIES)), [it("Expert") + " " + m for m in MODALITIES])
        ax.set_xlabel("Modalitas data " + it("input"))
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        for i in range(len(MODALITIES)):
            for j in range(len(MODALITIES)):
                ax.text(j, i, koma(A[i, j], 3), ha="center", va="center", fontsize=8.5,
                        color="white" if A[i, j] > 0.76 else INK, fontweight="bold" if i == j else "normal")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("AUC " + it("inner fold"))
        cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: koma(v, 2)))
        fig.tight_layout()
        fig.savefig(out / "specialization.png", dpi=NASKAH_DPI, bbox_inches="tight", pad_inches=0.03)


def _curve(ax, x, y, rule, chosen=None):
    ax.plot(x, y, color=RULE_COLOR[rule], lw=1.3, marker=RULE_MARKER[rule], markersize=2.5, label=RULE_LABEL[rule])
    if chosen is not None:
        ax.scatter([chosen[0]], [chosen[1]], s=40, facecolor=RULE_COLOR[rule], edgecolor="white", lw=1, zorder=5)


def curve_cv(backbone, out):
    """AUC inner CV terhadap rata-rata jumlah expert per outer fold (3 + 2 panel), gaya naskah."""
    ops = [load_json(paths.operating_points_json(backbone, o)) for o in OUTER_FOLDS]
    with naskah():
        fig = Figure(figsize=(NASKAH_W, 4.3))
        gs = fig.add_gridspec(2, 6)
        letak = [gs[0, 0:2], gs[0, 2:4], gs[0, 4:6], gs[1, 1:3], gs[1, 3:5]]
        axes = [fig.add_subplot(g) for g in letak[:len(ops)]]
        for k, (ax, op) in enumerate(zip(axes, ops)):
            for rule in RULE_COLOR:
                c = op["curves"][rule]
                i = c["values"].index(op["chosen"][rule])
                _curve(ax, c["mean_experts"], c["auc"], rule, (c["mean_experts"][i], c["auc"][i]))
            ref = op["reference_auc"]
            ax.axhline(ref, color=INK2, lw=0.8, ls="--")
            ax.axhline(ref - op["margin"], color=INK2, lw=0.8, ls=":")
            konf = it(op["config"].replace("proposed_", ""))
            ax.set_title(f"({'abcde'[k]}) " + it("Outer fold") + f" {int(op['outer']) + 1}, {konf}", loc="left", fontsize=8.5)
            ax.set_xlabel("Rata-rata jumlah " + it("expert"), fontsize=8.5)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
            sumbu_koma(ax, "x", 1); sumbu_koma(ax, "y", 3)
            ax.tick_params(labelsize=7.5)
        axes[0].set_ylabel("AUC " + it("inner fold"), fontsize=8.5)
        axes[3].set_ylabel("AUC " + it("inner fold"), fontsize=8.5)
        h, l = axes[0].get_legend_handles_labels()
        h += [axes[0].plot([], [], color=INK2, lw=0.8, ls="--")[0], axes[0].plot([], [], color=INK2, lw=0.8, ls=":")[0]]
        l += ["AUC acuan", "Acuan − " + koma(ops[0]["margin"], 2)]
        fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01), fontsize=7.5, columnspacing=1.0)
        fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=0.8, w_pad=0.6)
        fig.savefig(out / "curve_cv.png", dpi=NASKAH_DPI, bbox_inches="tight", pad_inches=0.03)


def curve_test(backbone, out):
    """Grid aturan keputusan pada konfigurasi terpilih tiap outer fold (prediksi 'proposed_sweep'); titik besar =
    hasil nilai operasional yang benar-benar dipakai (tiap outer fold memakai nilainya sendiri)."""
    res = paths.results_dir(backbone, "test")
    df = pd.read_csv(res / "curve.csv")
    df = df[df["method"] == "proposed_sweep"]
    if df.empty:
        raise ValueError(f"curve.csv tidak memuat method 'proposed_sweep': {sorted(df['method'].unique())}")
    perf = {c: pd.read_csv(res / f"performance_{c}.csv").set_index("label") for c in ("mean15", "full")}
    with naskah():
        fig = Figure(figsize=(NASKAH_W, 2.6))
        axes = fig.subplots(1, 2)
        for k, (ax, cond, judul) in enumerate(zip(axes, ("full", "mean15"), ("Kondisi lengkap", "Rata-rata 15 pola"))):
            for rule in RULE_COLOR:
                d = df[(df["condition"] == cond) & (df["rule"] == rule)].sort_values("mean_experts")
                op = perf[cond].loc[f"proposed_{rule}"]
                _curve(ax, d["mean_experts"], d["auc"], rule, (op["mean_experts"], op["auc"]))
            ax.set_title(f"({'ab'[k]}) {judul}", loc="left", fontsize=9)
            ax.set_xlabel("Rata-rata jumlah " + it("expert"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
            sumbu_koma(ax, "x", 1); sumbu_koma(ax, "y", 3)
        axes[0].set_ylabel("AUC pasien uji")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.0)
        fig.savefig(out / "curve_test.png", dpi=NASKAH_DPI, bbox_inches="tight", pad_inches=0.03)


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
