"""Versi naskah dua gambar preprocessing dengan label yang terbaca pada lebar area teks (Gambar 4.3 dan 4.4).

Gambar asli (outputs/figures/eda/b6_normalization_example.png, 11,9 inci, dan
outputs/preprocess/visual/UCSF-PDGM-0004.png, 13,2 inci) dibuat untuk notebook, sehingga judul panelnya hanya
sekitar 2,5 pt ketika dikecilkan ke lebar naskah. Panel citra diambil dari PNG asli apa adanya (cache citra tidak
diperlukan), lalu disusun ulang dengan gaya src.viz.naskah dan label bahasa Indonesia. Berkas asli tidak diubah;
hasilnya disimpan dengan akhiran _naskah.

    python tools/relabel_preprocess.py
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import MODALITIES  # noqa: E402
from src.viz import NASKAH_DPI, NASKAH_W, it, naskah  # noqa: E402


def runs(mask: np.ndarray, min_len: int = 30) -> list:
    idx = np.where(mask)[0]
    out, s, p = [], idx[0], idx[0]
    for x in idx[1:]:
        if x != p + 1:
            out.append((s, p + 1))
            s = x
        p = x
    out.append((s, p + 1))
    return [r for r in out if r[1] - r[0] >= min_len]


def grid(png: Path, n_rows: int, n_cols: int) -> list:
    """Panel citra pada PNG asli, dideteksi dari kolom dan baris yang bukan latar putih."""
    a = np.asarray(Image.open(png).convert("L"))
    isi = a < 240
    cols, rows = runs(isi.mean(0) > 0.5), runs(isi.mean(1) > 0.5)
    assert (len(rows), len(cols)) == (n_rows, n_cols), (png.name, rows, cols)
    return [[a[r0:r1, c0:c1] for c0, c1 in cols] for r0, r1 in rows]


def normalisasi():
    src = ROOT / "outputs/figures/eda/b6_normalization_example.png"
    panel = grid(src, 1, 3)[0]
    judul = ["Citra mentah", "Sesudah koreksi " + it("bias field"), "Sesudah " + it("clipping") + " dan Z-Score"]
    from matplotlib.figure import Figure
    with naskah():
        fig = Figure(figsize=(NASKAH_W, 2.05))
        axes = fig.subplots(1, 3)
        for ax, img, t in zip(axes, panel, judul):
            ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="none")
            ax.set_title(t, fontsize=8.5)
            ax.axis("off")
        fig.tight_layout(w_pad=0.4)
        out = src.with_name(src.stem + "_naskah.png")
        fig.savefig(out, dpi=NASKAH_DPI, bbox_inches="tight", pad_inches=0.03)
    return out


def anchor():
    src = ROOT / "outputs/preprocess/visual/UCSF-PDGM-0004.png"
    panel = grid(src, 4, 6)
    kolom = ["z = 51", "z = 72", "z = 93", "z = 111", "z = 132", it("Slice") + " pusat\n(z = 93)"]
    from matplotlib.figure import Figure
    with naskah():
        fig = Figure(figsize=(NASKAH_W, 4.1))
        axes = fig.subplots(4, 6)
        for i, m in enumerate(MODALITIES):
            for j in range(6):
                ax = axes[i, j]
                ax.imshow(panel[i][j], cmap="gray", vmin=0, vmax=255, interpolation="none")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                for s in ax.spines.values():
                    s.set_visible(False)
                if i == 0:
                    ax.set_title(kolom[j], fontsize=8.5)
                if j == 0:
                    ax.set_ylabel(m, fontsize=9, rotation=0, ha="right", va="center", labelpad=4)
        fig.tight_layout(w_pad=0.2, h_pad=0.25)
        out = src.with_name(src.stem + "_naskah.png")
        fig.savefig(out, dpi=NASKAH_DPI, bbox_inches="tight", pad_inches=0.03)
    return out


if __name__ == "__main__":
    print(normalisasi())
    print(anchor())
