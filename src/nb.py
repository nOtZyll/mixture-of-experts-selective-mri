"""Utilitas kecil untuk notebook: gaya, Markdown, tampilkan kode sumber, tabel rata-rata ± SD."""
import inspect
import warnings

import pandas as pd
from IPython.display import Image, Markdown, display

from src import viz


def setup():
    try:                                             # pastikan gambar tampil di notebook
        from IPython import get_ipython
        ip = get_ipython()
        if ip is not None:
            ip.run_line_magic("matplotlib", "inline")
    except Exception:  # noqa: BLE001
        pass
    viz.apply_rc()
    pd.set_option("display.max_columns", None)       # semua kolom
    pd.set_option("display.max_colwidth", None)      # teks sel tidak dipotong "..."
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.width", None)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    warnings.filterwarnings("ignore", category=UserWarning, module="torch")


def md(text: str):
    display(Markdown(text))


def show_source(*objs):
    """Tampilkan kode fungsi / kelas dari src/ supaya alurnya terbaca di notebook."""
    for o in objs:
        display(Markdown(f"```python\n{inspect.getsource(o).rstrip()}\n```"))


def save_show(fig, name: str, folder: str) -> None:
    """Simpan gambar ke outputs/figures/{folder}/{name}.png (dpi 200) untuk naskah, lalu tampilkan di notebook."""
    import matplotlib.pyplot as plt
    from src import paths
    out = paths.outputs() / "figures" / folder
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.show()


def show_png(path, width=900):
    if path.exists():
        display(Image(filename=str(path), width=width))
    else:
        md(f"*{path} belum ada.*")


def save_naskah(fig, path, width=900):
    """Simpan gambar naskah (300 dpi, tepi rapat) ke path, lalu tampilkan berkas PNG yang tersimpan."""
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=viz.NASKAH_DPI, bbox_inches="tight", pad_inches=0.03)
    show_png(path, width)
    return path


def show_table(df: pd.DataFrame, path=None):
    """Tabel naskah tanpa kolom indeks; bila path diberikan, isinya juga disimpan sebagai CSV di path itu."""
    if path is not None:
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8")
    display(df.style.hide(axis="index"))


def ci_table(df: pd.DataFrame, metrics, label_col="label", digits=3) -> pd.DataFrame:
    """AUC sebagai 'titik [bawah–atas]' (IK 95% bootstrap); metrik lain nilai titik."""
    out = pd.DataFrame({"metode": [viz.METHOD_LABEL.get(x, x) for x in df[label_col]]})
    for m in metrics:
        if m == "auc" and "auc_low" in df:
            out["AUC [IK 95%]"] = [f"{a:.{digits}f} [{lo:.{digits}f}–{hi:.{digits}f}]"
                                   for a, lo, hi in zip(df["auc"], df["auc_low"], df["auc_high"])]
        else:
            out[m] = df[m].round(digits).to_numpy()
    return out.set_index("metode")


def mean_sd_table(df: pd.DataFrame, metrics, label_col="label", digits=3) -> pd.DataFrame:
    """Kolom '{m}_mean' dan '{m}_sd' -> satu kolom teks 'mean ± sd' per metrik."""
    out = pd.DataFrame({"metode": [viz.METHOD_LABEL.get(x, x) for x in df[label_col]]})
    for m in metrics:
        out[m] = [f"{a:.{digits}f} ± {b:.{digits}f}" for a, b in zip(df[f"{m}_mean"], df[f"{m}_sd"].fillna(0))]
    return out.set_index("metode")
