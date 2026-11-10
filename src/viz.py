"""Gaya visual bersama untuk notebook dan gambar naskah.

Palet kategorikal mengikuti urutan tetap (lolos validasi CVD untuk pasangan bersebelahan); warna mengikuti
entitas (modalitas, metode, aturan), tidak pernah peringkat. Sekuensial = satu hue biru, terang -> gelap.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from src.config import MODALITIES

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK2, MUTED, GRID, SURFACE, LIGHT = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb", "#d9d8d3"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

MOD_COLOR = {"T1": PALETTE[0], "T1c": PALETTE[1], "T2": PALETTE[2], "FLAIR": PALETTE[6]}
CLASS_COLOR = {0: PALETTE[2], 1: PALETTE[0]}
CLASS_LABEL = {0: "derajat 2–3 (kelas 0)", 1: "derajat 4 (kelas 1)"}
SPLIT_COLOR = {"train": "#b7d3f6", "val": PALETTE[1], "test": PALETTE[2]}
FOLD_COLOR = {f: PALETTE[i] for i, f in enumerate(range(5))}

RULE_COLOR = {"top_p": PALETTE[0], "top_k": PALETTE[1], "threshold": PALETTE[2]}
RULE_MARKER = {"top_p": "o", "top_k": "s", "threshold": "^"}
RULE_LABEL = {"top_p": "Top-p", "top_k": "Top-k", "threshold": "Threshold"}

METHOD_LABEL = {
    "proposed_top_p": "Diusulkan (Top-p)", "proposed_top_k": "Diusulkan (Top-k)",
    "proposed_threshold": "Diusulkan (threshold)", "pre_execution_gating": "Pre-Execution Gating",
    "proposed_entropy": "Konfigurasi entropy", "proposed_curriculum": "Konfigurasi curriculum",
    "concat_fusion": "Concatenation Fusion", "post_expert_gating": "Post-Expert Gating",
    "static_weight_gating": "Static-Weight Gating", "single_modality": "Single-Modality (T1c)",
}
METHOD_COLOR = {
    "proposed_top_p": PALETTE[0], "concat_fusion": PALETTE[1], "post_expert_gating": PALETTE[2],
    "static_weight_gating": PALETTE[3], "single_modality": PALETTE[4], "proposed_top_k": PALETTE[5],
    "pre_execution_gating": PALETTE[6], "proposed_threshold": PALETTE[7],
    "proposed_entropy": PALETTE[0], "proposed_curriculum": PALETTE[5],
}
METHOD_ORDER = ["proposed_top_p", "proposed_top_k", "proposed_threshold", "pre_execution_gating",
                "post_expert_gating", "concat_fusion", "static_weight_gating", "single_modality",
                "proposed_entropy", "proposed_curriculum"]
COUNT_COLORS = ["#cde2fb", "#86b6ef", "#2a78d6", "#104281"]     # 1, 2, 3, 4 expert (ramp sekuensial)


def apply_rc():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "font.size": 10, "axes.titlesize": 11, "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 5, "figure.dpi": 110,
    })


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)


def show_slice(ax, img, title="", vmin=None, vmax=None, robust=False, cmap="gray"):
    """Slice aksial (X, Y) dari volume RAS+: sumbu horizontal = kiri-kanan, vertikal = posterior-anterior."""
    img = np.asarray(img, dtype=np.float32)
    if robust:
        nz = img[img != 0]
        vmin, vmax = np.percentile(nz, [1, 99]) if nz.size else (0, 1)
    ax.imshow(img.T, cmap=cmap, origin="lower", vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def bar(ax, labels, values, color=None, title="", fmt="{:,}", ylabel=None):
    bars = ax.bar([str(x) for x in labels], values, color=color or PALETTE[0], edgecolor=SURFACE, linewidth=2)
    for b, v in zip(bars, values):
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom",
                    fontsize=9, color=INK, xytext=(0, 2), textcoords="offset points")
    ax.set_title(title)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


def heatmap(ax, A, xlabels, ylabels, title="", fmt="{:.3f}", cmap=SEQ, vmin=None, vmax=None, bold_diag=False,
            annotate=True):
    A = np.asarray(A, dtype=float)
    lo = np.nanmin(A) if vmin is None else vmin
    hi = np.nanmax(A) if vmax is None else vmax
    im = ax.imshow(A, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
    ax.set_xticks(range(len(xlabels)), xlabels, rotation=30, ha="right")
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.grid(False)
    ax.set_title(title)
    if not annotate:
        return im
    thr = lo + 0.6 * (hi - lo)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if np.isnan(A[i, j]):
                continue
            ax.text(j, i, fmt.format(A[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if A[i, j] > thr else INK,
                    fontweight="bold" if (bold_diag and i == j) else "normal")
    return im


def order_labels(labels) -> list:
    present = set(labels)
    return [l for l in METHOD_ORDER if l in present] + sorted(present - set(METHOD_ORDER))


def weight_bars(ax, w, S=None, title="", labels=MODALITIES):
    """Bobot routing; expert yang dijalankan berwarna, yang dilewati abu-abu."""
    S = np.ones(len(w), bool) if S is None else np.asarray(S, bool)
    colors = [PALETTE[0] if s else LIGHT for s in S]
    bars = ax.bar(list(labels), w, color=colors, edgecolor=SURFACE, linewidth=2)
    for b, v, s in zip(bars, w, S):
        ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom",
                    fontsize=8, color=INK if s else MUTED, xytext=(0, 2), textcoords="offset points")
    ax.set_ylim(0, 1.08)
    ax.set_title(title, fontsize=9)
    ax.grid(axis="x", visible=False)


def pattern_label(p: str) -> str:
    """'1011' -> 'T1+T2+FLAIR'."""
    return "+".join(m for m, ch in zip(MODALITIES, str(p)) if ch == "1")
