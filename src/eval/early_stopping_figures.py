"""Gambar kurva early stopping final model (test set terpisah, arahan pembimbing 1 Des 2026), gaya naskah.

Dibaca dari outputs/checkpoints/{backbone}/sep/early_stopping/early_stopping.json (src.eval.separate_test, langkah
es), tanpa training. Setiap model dilatih sampai max_epochs sambil merekam loss; epoch berhenti disimulasikan dari
kurva itu, lalu model dilatih ulang sampai epoch terpilih. Karena itu kurva tersedia sampai max_epochs, dan bagian
sesudah titik berhenti (diarsir) tidak dijalankan pada final model.
  Tahap 2: satu gambar per expert (Gambar 4.7-4.10 naskah). Training loss = WCE pasien train (mode eval).
  Tahap 3: satu gambar 2 x 2 untuk keempat metode (Gambar 4.12 naskah). Training loss = rata-rata loss batch
           (pola ketersediaan acak, termasuk suku regularisasi), validation loss = rata-rata WCE 15 pola.

Output: outputs/figures/{backbone}/early_stopping_stage2_{modalitas}.png, early_stopping_stage3.png
Jalankan:  python -m src.eval.early_stopping_figures --backbone dinov2_vitb14
"""
import argparse
import sys

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from src import paths
from src.common import load_json
from src.config import BACKBONES, MODALITIES
from src.viz import INK, INK2, METHOD_COLOR, MOD_COLOR, MUTED, PALETTE, NASKAH_DPI, NASKAH_W, it, naskah, sumbu_koma

STAGE3 = (("concat_fusion", it("Concatenation Fusion")), ("post_expert_gating", it("Post-Expert Gating")),
          ("static_weight_gating", it("Static-Weight Gating")), ("proposed", "Metode yang diusulkan"))
STAGE3_COLOR = {"proposed": METHOD_COLOR["proposed_top_p"], "concat_fusion": METHOD_COLOR["concat_fusion"],
                "post_expert_gating": METHOD_COLOR["post_expert_gating"],
                "static_weight_gating": METHOD_COLOR["static_weight_gating"]}


def load_log(backbone: str) -> dict:
    path = paths.sep_es_dir(backbone) / "early_stopping.json"
    if not path.exists():
        raise SystemExit(f"{path} belum ada. Jalankan: python -m src.eval.separate_test --backbone {backbone} --steps es")
    return load_json(path)


def _panel(ax, d: dict, color, small=False):
    """Satu panel kurva early stopping. Kembalian handle legenda."""
    c, tr, tl = np.asarray(d["curve"]), np.asarray(d["train_curve"]), np.asarray(d["trailing"])
    x = np.arange(1, len(c) + 1)
    e, s = int(d["epochs"]), int(d["stopped_at"])
    fs = 7.5 if small else 8
    ax.axvspan(s, len(c) + 1, color=MUTED, alpha=0.12, lw=0, label="Sesudah berhenti")
    ax.plot(x, tr, color=INK2, lw=1.1, label=it("Training loss"))
    ax.plot(x, c, color=color, lw=1.1, label=it("Validation loss"))
    ax.plot(x, tl, color=INK, lw=0.9, ls="--", label="Rata-rata 5 " + it("epoch") + " terakhir")
    ax.axvline(e, color=PALETTE[7], lw=0.9, ls=":", label=it("Epoch") + " terpilih")
    ax.text(e, 0.97, " " + str(e), transform=ax.get_xaxis_transform(), fontsize=fs, color=PALETTE[7], va="top")
    ax.text(s, 0.97, " " + str(s), transform=ax.get_xaxis_transform(), fontsize=fs, color=MUTED, va="top")
    ax.set_xlim(0, len(c) + 1)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    sumbu_koma(ax, "y", 1)


def stage2_figures(backbone: str, log: dict, out) -> list:
    saved = []
    for m in MODALITIES:
        with naskah():
            fig = Figure(figsize=(NASKAH_W, 1.75))
            ax = fig.subplots()
            _panel(ax, log["stage2"][m], MOD_COLOR[m])
            ax.set_xlabel(it("Epoch"))
            ax.set_ylabel(it("Loss"))
            h, lab = ax.get_legend_handles_labels()
            fig.legend(h, lab, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), fontsize=7.5, handlelength=1.5,
                       columnspacing=1.0, borderaxespad=0.0)
            fig.tight_layout(rect=(0, 0, 1, 0.86), pad=0.3)
            path = out / f"early_stopping_stage2_{m}.png"
            fig.savefig(path, dpi=NASKAH_DPI, bbox_inches="tight", pad_inches=0.03)
            saved.append(path)
    return saved


def stage3_figure(backbone: str, log: dict, out):
    with naskah():
        fig = Figure(figsize=(NASKAH_W, 2.75))
        axes = fig.subplots(2, 2, sharex=True).ravel()
        for k, (ax, (fam, nama)) in enumerate(zip(axes, STAGE3)):
            _panel(ax, log["stage3"][fam], STAGE3_COLOR[fam], small=True)
            ax.set_title(f"({'abcd'[k]}) " + nama, loc="left", fontsize=8.5)
            ax.tick_params(labelsize=7.5)
        for ax in axes[2:]:
            ax.set_xlabel(it("Epoch"), fontsize=8.5)
        for ax in axes[::2]:
            ax.set_ylabel(it("Loss"), fontsize=8.5)
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01), fontsize=7.5, columnspacing=1.0,
                   handlelength=1.5)
        fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=0.3, w_pad=0.8)
        path = out / "early_stopping_stage3.png"
        fig.savefig(path, dpi=NASKAH_DPI, bbox_inches="tight", pad_inches=0.03)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    args = ap.parse_args(argv)
    log = load_log(args.backbone)
    out = paths.figures_dir(args.backbone)
    out.mkdir(parents=True, exist_ok=True)
    saved = stage2_figures(args.backbone, log, out) + [stage3_figure(args.backbone, log, out)]
    print("tersimpan: " + ", ".join(p.name for p in saved))
    return 0


if __name__ == "__main__":
    sys.exit(main())
