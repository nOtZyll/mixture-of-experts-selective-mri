"""Beri label ulang gambar kualitatif yang sudah ada dengan gaya naskah, tanpa membaca cache citra.

Gambar asli di outputs/figures/<backbone>/qualitative_test/asli/ dibuat dengan versi lama save_figure (judul y = 1, p(kelas 1),
titik desimal, dan "dijalankan 0%/100%"; judul atas menimpa label panel). Cache citra (cache/img) hanya ada di
komputer eksperimen, sehingga keempat panel MRI diambil dari PNG lama apa adanya, lalu label disusun ulang persis
seperti src.eval.qualitative.save_figure versi sekarang dari qualitative_disagreement.csv dan qualitative_worst.csv.
Hasilnya disimpan di outputs/figures/<backbone>/qualitative_test/ dengan nama yang sama; berkas di asli/ tidak diubah.
Bila cache citra tersedia, cukup jalankan  python -m src.eval.qualitative --backbone <b> --figures.

    python tools/relabel_qualitative.py --backbone dinov2_vitb14
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import paths  # noqa: E402
from src.config import MODALITIES  # noqa: E402
from src.eval.patterns import SET  # noqa: E402
from src.viz import CLASS_LABEL_NASKAH, NASKAH_DPI, NASKAH_W, it, koma, naskah  # noqa: E402

# Kotak keempat panel pada PNG lama (1320 x 374 piksel): kolom [x0, x1), baris [y0, y1).
PANEL_X = [(18, 324), (344, 650), (670, 976), (996, 1302)]
PANEL_Y = (52, 357)


def panels(png: Path) -> list:
    a = np.asarray(Image.open(png).convert("L"))
    assert a.shape == (374, 1320), (png.name, a.shape)
    out = []
    for x0, x1 in PANEL_X:
        p = a[PANEL_Y[0]:PANEL_Y[1], x0:x1]
        assert (p[:, :3] < 235).all() and (p[:, -3:] < 235).all(), f"batas panel bergeser: {png.name}"
        out.append(p)
    return out


def relabel(png: Path, row: pd.Series, out_png: Path):
    """Susunan dan teks sama dengan src.eval.qualitative.save_figure."""
    from matplotlib.figure import Figure

    imgs = panels(png)
    with naskah():
        fig = Figure(figsize=(NASKAH_W, 1.95))
        axes = fig.subplots(1, len(MODALITIES))
        for ax, img, m in zip(axes, imgs, MODALITIES):
            ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="none")
            status = "dijalankan" if row[f"S_{m}"] > 0.5 else "dilewati"
            ax.set_title(f"{m}\nw = {koma(row[f'w_{m}'], 2)}, {status}", fontsize=8)
            ax.axis("off")
        note = ""
        if row.get("lesion_not_seen") == True or row.get("core_not_seen") == True:  # noqa: E712 (NaN -> False)
            note = ";  tumor tidak termuat " + it("anchor")
        fig.text(0.5, 0.995, f"Label {CLASS_LABEL_NASKAH[int(row['y'])]};  probabilitas derajat 4 = "
                             f"{koma(row['prob1'], 2)}{note}", ha="center", va="top", fontsize=8.5)
        fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.3)
        fig.savefig(out_png, dpi=NASKAH_DPI, bbox_inches="tight", pad_inches=0.03)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True)
    args = ap.parse_args(argv)
    res = paths.results_dir(args.backbone, SET)
    fig_dir = paths.figures_dir(args.backbone) / f"qualitative_{SET}"
    n = 0
    for tag in ("disagreement", "worst"):
        table = pd.read_csv(res / f"qualitative_{tag}.csv", index_col=0)
        for pid, row in table.iterrows():
            relabel(fig_dir / "asli" / f"{tag}_{pid}.png", row, fig_dir / f"{tag}_{pid}.png")
            n += 1
    print(f"{n} gambar diberi label ulang di {fig_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
