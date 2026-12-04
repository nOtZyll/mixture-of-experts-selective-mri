"""Gambar naskah skripsi Bab IV dengan gaya naskah (src.viz.naskah): selebar area teks 5,5 inci, huruf serif,
koma desimal, istilah Inggris miring, nama kelas "derajat 2–3" dan "derajat 4", dan tanpa judul di dalam gambar.

Seluruh gambar dibaca dari hasil yang sudah tersimpan di outputs/ (tanpa training). Notebook memanggil fungsi di
modul ini sehingga gambar pada notebook dan pada naskah identik. Gambar yang memerlukan citra MRI (contoh
normalisasi, contoh preprocessing, kasus kualitatif) dan kurva Tahap 3 (riwayat checkpoint) dibuat oleh
src/eval/qualitative.py, src/data/preprocess.py, dan src/eval/training_curves.py dengan gaya yang sama.

Output: outputs/figures/eda/*.png dan outputs/figures/{backbone}/*.png (nama berkas sama dengan sebelumnya).
Jalankan:  python -m src.eval.naskah_figures --backbone dinov2_vitb14 [--only nama1 nama2]
"""
import argparse
import sys

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src import paths, viz
from src.common import load_json
from src.config import BACKBONES, CFG, MODALITIES, OUTER_FOLDS
from src.viz import (INK, INK2, METHOD_COLOR, METHOD_LABEL_NASKAH as ML, PALETTE, RULE_COLOR,
                     RULE_LABEL_NASKAH, RULE_MARKER, it, koma, naskah, pattern_label, sumbu_koma)

W = viz.NASKAH_W
MAIN = ["proposed_top_p", "proposed_top_k", "proposed_threshold", "pre_execution_gating", "post_expert_gating",
        "concat_fusion", "static_weight_gating", "single_modality"]
COMP = ["concat_fusion", "post_expert_gating", "static_weight_gating"]
T1C_I = MODALITIES.index("T1c")


def _save(fig, name: str, folder: str):
    out = paths.outputs() / "figures" / folder
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=viz.NASKAH_DPI, bbox_inches="tight", pad_inches=0.03)
    return out / f"{name}.png"


def _panel(ax, huruf):
    ax.set_title(f"({huruf})", loc="left", fontsize=9.5, pad=3)


def _urut_pola(pats, t1c_dulu=False):
    if t1c_dulu:
        return sorted(pats, key=lambda p: (p[T1C_I] == "1", -p.count("1"), p))
    return sorted(pats, key=lambda p: (-p.count("1"), p))


# ------------------------------------------------------------------------------------------------------ EDA
def a1_class_distribution():
    c = load_json(paths.audit_dir() / "audit.json")["checks"]["2_counts"]["counts"]
    g, k = c["grade"], c["class"]
    n = sum(k.values())
    with naskah():
        fig = Figure(figsize=(W, 2.1))
        ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.25, 1]})
        for ax, lab, val, col in ((ax1, [f"Derajat {d}" for d in ("2", "3", "4")], [g["2"], g["3"], g["4"]],
                                   [viz.CLASS_COLOR[0], viz.CLASS_COLOR[0], viz.CLASS_COLOR[1]]),
                                  (ax2, ["Derajat 2–3", "Derajat 4"], [k["0"], k["1"]],
                                   [viz.CLASS_COLOR[0], viz.CLASS_COLOR[1]])):
            b = ax.bar(lab, val, color=col, width=0.6)
            for r, v in zip(b, val):
                ax.annotate(f"{v} ({koma(100 * v / n, 1)}%)", (r.get_x() + r.get_width() / 2, v), ha="center",
                            va="bottom", xytext=(0, 2), textcoords="offset points", fontsize=8.5)
            ax.set_ylim(0, max(val) * 1.18)
            ax.grid(axis="x", visible=False)
        ax1.set_ylabel("Jumlah pasien")
        _panel(ax1, "a"); _panel(ax2, "b")
        fig.tight_layout(w_pad=1.5)
        return _save(fig, "a1_class_distribution", "eda")


def b6_intensity_nonuniformity():
    from src.data import eda
    I = pd.read_csv(eda.eda_dir() / "intensity.csv")
    wide = I.pivot_table(index=["pid", "modality"], columns="version", values="slice_median_cv").dropna()
    with naskah():
        fig = Figure(figsize=(W, 2.4))
        ax = fig.subplots()
        pos = np.arange(len(MODALITIES))
        for k, (ver, col, lab) in enumerate((("mentah", "#b7d3f6", "Citra mentah"),
                                             ("bias", PALETTE[0], "Terkoreksi " + it("bias field")))):
            data = [wide.xs(m, level="modality")[ver].values for m in MODALITIES]
            bp = ax.boxplot(data, positions=pos + (k - 0.5) * 0.34, widths=0.28, patch_artist=True,
                            showfliers=False, medianprops={"color": INK, "linewidth": 1})
            for p in bp["boxes"]:
                p.set_facecolor(col); p.set_edgecolor(INK2)
            ax.plot([], [], color=col, lw=7, label=lab)
        ax.set_xticks(pos, MODALITIES)
        ax.set_ylabel("Koefisien variasi\nantar-" + it("slice"))
        sumbu_koma(ax, "y", 3)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
        ax.grid(axis="x", visible=False)
        fig.tight_layout()
        return _save(fig, "b6_intensity_nonuniformity", "eda")


def b6_normalization_example(pid, mod, z, raw, bias, normed, mask):
    """Contoh normalisasi intensitas satu pasien (dipanggil notebook 01b yang memuat citra NIfTI)."""
    with naskah():
        fig = Figure(figsize=(W, 2.05))
        axes = fig.subplots(1, 3)
        judul = ("(a) Citra mentah", "(b) Terkoreksi " + it("bias field"), "(c) " + it("Clipping") + " dan " + it("Z-Score"))
        for ax, img, t in zip(axes, (raw, bias, normed), judul):
            viz.show_slice(ax, np.where(mask, img, 0)[:, :, z], "", robust=True)
            ax.set_title(t, fontsize=9)
        fig.tight_layout(w_pad=0.6)
        return _save(fig, "b6_normalization_example", "eda")


def c8_tumor_position():
    from src.data import eda
    P = pd.read_csv(eda.eda_dir() / "patients.csv")
    n_a, step = CFG["preprocess"]["n_anchors"], CFG["preprocess"]["anchor_step"]
    lo, hi = -step * (n_a // 2) - 1, step * (n_a - n_a // 2 - 1) + 2
    with naskah():
        fig = Figure(figsize=(W, 2.2))
        axes = fig.subplots(1, 2, sharey=True)
        for i, (r, nama) in enumerate((("lesi", "area abnormal"), ("core", "inti tumor"))):
            ax = axes[i]
            off = (P[f"{r}_z_centroid"] - P["z_c"]).dropna()
            ax.axvspan(lo, hi, color="#999999", alpha=0.15, lw=0, label=f"Rentang {n_a} " + it("anchor"))
            ax.hist(off, bins=40, color=PALETTE[i])
            ax.axvline(0, color=INK, lw=0.8)
            ax.axvline(off.median(), color=INK, ls="--", lw=0.8, label="Median")
            ax.set_xlabel(f"Pusat {nama} − " + it("slice") + " pusat (" + it("slice") + ")")
            _panel(ax, "ab"[i])
        axes[0].set_ylabel("Jumlah pasien")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=1.0)
        return _save(fig, "c8_tumor_position", "eda")


def c9_anchor_coverage():
    from src.data import eda
    prof = eda.load_profiles()
    configs = [(n, s) for s in (2, 3, 4) for n in range(8, 49, 4)]
    cov = eda.coverage_table(prof, configs)
    summ = (cov.groupby(["step", "n_anchors", "region"])
            .agg(median_seen=("frac_seen", "median"), p10_seen=("frac_seen", lambda s: s.quantile(.1)),
                 none_seen=("none_seen", "sum"), max_seen=("max_slice_seen", "mean")).reset_index())
    judul = (("median_seen", "Median porsi " + it("voxel") + " inti tumor termuat"),
             ("p10_seen", "Persentil ke-10 porsi " + it("voxel") + " termuat"),
             ("none_seen", "Pasien tanpa inti tumor termuat"),
             ("max_seen", "Proporsi " + it("slice") + " inti terbesar termuat"))
    with naskah():
        fig = Figure(figsize=(W, 4.3))
        axes = fig.subplots(2, 2).ravel()
        for k, (ax, (col, lab)) in enumerate(zip(axes, judul)):
            for j, s in enumerate((2, 3, 4)):
                d = summ[(summ["region"] == "core") & (summ["step"] == s)]
                ax.plot(d["n_anchors"], d[col], marker="o", markersize=3, color=PALETTE[j], label=f"Jarak {s} " + it("slice"))
            ax.axvline(16, color="#999999", ls=":", lw=0.8)
            ax.axvline(CFG["preprocess"]["n_anchors"], color=INK, ls="--", lw=0.8)
            ax.set_title(f"({'abcd'[k]}) " + lab, loc="left", fontsize=9)
            ax.set_xlabel("Jumlah " + it("anchor"))
            if col != "none_seen":
                sumbu_koma(ax, "y", 2 if col == "p10_seen" else 1)
        axes[0].legend(loc="lower right", fontsize=7.5)
        fig.tight_layout(h_pad=0.8, w_pad=1.0)
        return _save(fig, "c9_anchor_coverage", "eda")


# ------------------------------------------------------------------------------------------- performa
def _res(backbone):
    return paths.results_dir(backbone, "test")


def performance_vs_experts(backbone):
    res = _res(backbone)
    tabs = {k: pd.read_csv(res / f"performance_{k}.csv") for k in ("full", "mean15")}
    with naskah():
        fig = Figure(figsize=(W, 2.9))
        axes = fig.subplots(1, 2, sharey=True)
        for i, (ax, (judul, d)) in enumerate(zip(axes, (("Kondisi lengkap", tabs["full"]),
                                                       ("Rata-rata 15 pola", tabs["mean15"])))):
            for _, r in d[d["label"].isin(MAIN)].set_index("label").loc[[l for l in MAIN if l in set(d["label"])]].reset_index().iterrows():
                ax.errorbar(r["mean_experts"], r["auc"], yerr=[[r["auc"] - r["auc_low"]], [r["auc_high"] - r["auc"]]],
                            fmt="o", markersize=5, capsize=2, lw=1, color=METHOD_COLOR[r["label"]],
                            label=ML[r["label"]])
            ax.set_title(f"({'ab'[i]}) {judul}", loc="left", fontsize=9.5)
            ax.set_xlabel("Rata-rata jumlah " + it("expert"))
            sumbu_koma(ax, "x")
        axes[0].set_ylabel("AUC (" + it("confidence interval") + " 95%)")
        sumbu_koma(axes[0], "y", 2)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=7.5, columnspacing=1.0)
        fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=1.0)
        return _save(fig, "performance_vs_experts", backbone)


def auc_by_pattern(backbone):
    bp = pd.read_csv(_res(backbone) / "performance_by_pattern.csv", dtype={"pattern": str})
    bp["pattern"] = bp["pattern"].str.zfill(4)
    labels = [l for l in MAIN if l in set(bp["label"])]
    pats = _urut_pola(bp["pattern"].unique())
    A = bp.pivot_table(index="pattern", columns="label", values="auc").reindex(index=pats, columns=labels).to_numpy()
    with naskah():
        fig = Figure(figsize=(W, 3.5))
        ax = fig.subplots()
        im = ax.imshow(A, cmap=viz.SEQ, vmin=0.75, vmax=0.95, aspect="auto")
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                if np.isnan(A[i, j]):
                    ax.text(j, i, "–", ha="center", va="center", fontsize=7.5, color=INK2)
                else:
                    ax.text(j, i, koma(A[i, j], 3), ha="center", va="center", fontsize=7.5,
                            color="white" if A[i, j] > 0.87 else INK)
        ax.set_xticks(range(len(labels)), [ML[l].replace(" (diusulkan)", "\n(diusulkan)") for l in labels],
                      rotation=35, ha="right", rotation_mode="anchor", fontsize=7.5)
        ax.set_yticks(range(len(pats)), [pattern_label(p) for p in pats], fontsize=8)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_ticks([0.75, 0.80, 0.85, 0.90, 0.95])
        cb.set_label("AUC"); cb.ax.yaxis.set_major_formatter(viz.FuncFormatter(lambda v, _: koma(v, 2)))
        fig.tight_layout()
        return _save(fig, "auc_by_pattern", backbone)


def noninferiority(backbone):
    boot = pd.read_csv(_res(backbone) / "bootstrap.csv")
    boot = boot.sort_values(["condition", "rule", "comparator"], ascending=[True, True, True]).reset_index(drop=True)
    urut_rule = {"top_p": 0, "top_k": 1, "threshold": 2}
    boot = boot.assign(o1=boot["condition"].map({"full": 0, "mean15": 1}), o2=boot["rule"].map(urut_rule)) \
               .sort_values(["o1", "o2", "comparator"]).reset_index(drop=True)
    margin = CFG["eval"]["ni_margin"]
    with naskah():
        fig = Figure(figsize=(W, 3.6))
        ax = fig.subplots()
        ylab = []
        for i, r in boot.iterrows():
            col = RULE_COLOR[r["rule"]]
            ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=col, lw=1.4)
            ax.scatter([r["delta_auc"]], [i], s=22, zorder=5, lw=1.2, edgecolor=col,
                       color=col if r["non_inferior"] else "white", marker=RULE_MARKER[r["rule"]])
            ylab.append(f"{RULE_LABEL_NASKAH[r['rule']]} vs {ML[r['comparator']]}")
        n_full = int((boot["condition"] == "full").sum())
        ax.axhline(n_full - 0.5, color=INK2, lw=0.8)
        ax.text(1.0, n_full / 2 - 0.5, "Kondisi\nlengkap", transform=ax.get_yaxis_transform(), ha="left",
                va="center", fontsize=8)
        ax.text(1.0, n_full + (len(boot) - n_full) / 2 - 0.5, "Rata-rata\n15 pola", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=8)
        ax.set_yticks(range(len(boot)), ylab, fontsize=7.5); ax.invert_yaxis()
        ax.axvline(0, color=INK2, lw=0.8)
        ax.axvline(-margin, color=PALETTE[7], ls="--", lw=0.9)
        ax.text(-margin, -1.1, " " + it("Margin") + f" −{koma(margin, 2)}", color=PALETTE[7], fontsize=8, va="bottom")
        ax.set_xlabel("Selisih AUC terhadap pembanding (" + it("confidence interval") + " 95%)")
        sumbu_koma(ax, "x", 2)
        ax.grid(axis="y", visible=False)
        ax.scatter([], [], s=22, color=INK2, label=it("Non-inferior"))
        ax.scatter([], [], s=22, color="white", edgecolor=INK2, label="Tidak " + it("non-inferior"))
        ax.legend(loc="lower left", fontsize=7.5)
        fig.tight_layout()
        return _save(fig, "noninferiority", backbone)


def noninferiority_by_pattern(backbone):
    bpat = pd.read_csv(_res(backbone) / "bootstrap_by_pattern.csv", dtype={"pattern": str})
    per = bpat[bpat["condition"] == "pattern"].copy()
    per["pattern"] = per["pattern"].str.zfill(4)
    pats = _urut_pola(per["pattern"].unique(), t1c_dulu=True)
    comps = [c for c in COMP if c in set(per["comparator"])]
    margin = CFG["eval"]["ni_margin"]
    with naskah():
        fig = Figure(figsize=(W, 4.2))
        ax = fig.subplots()
        for j, m in enumerate(comps):
            d = per[per["comparator"] == m].set_index("pattern").loc[pats]
            yy = np.arange(len(pats)) + (j - 1) * 0.26
            col = METHOD_COLOR[m]
            ax.hlines(yy, d["ci_low"], d["ci_high"], color=col, lw=1.3)
            below = d["ci_high"].to_numpy() < 0
            ax.scatter(d["delta_auc"], yy, s=16, color=np.where(below, col, "white").tolist(), edgecolor=col,
                       lw=1, zorder=5, label="Terhadap " + ML[m])
        n_no = sum(p[T1C_I] == "0" for p in pats)
        ax.axhline(n_no - 0.5, color=INK2, lw=0.8)
        ax.text(1.0, n_no / 2 - 0.5, "Tanpa\nT1c", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8)
        ax.text(1.0, n_no + (len(pats) - n_no) / 2 - 0.5, "Dengan\nT1c", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=8)
        ax.set_yticks(range(len(pats)), [pattern_label(p) for p in pats], fontsize=8); ax.invert_yaxis()
        ax.axvline(0, color=INK2, lw=0.8)
        ax.axvline(-margin, color=PALETTE[7], ls="--", lw=0.9)
        ax.set_xlabel("Selisih AUC terhadap pembanding (" + it("confidence interval") + " 95%)")
        sumbu_koma(ax, "x", 2)
        ax.grid(axis="y", visible=False)
        ax.scatter([], [], s=16, color=INK2, label=it("Confidence interval") + " seluruhnya di bawah nol")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=7.5)
        fig.tight_layout()
        return _save(fig, "noninferiority_by_pattern", backbone)


# ---------------------------------------------------------------------------------------------- biaya
def cost_nested_by_pattern(backbone):
    from src.cost.common import cost_csv
    lo = pd.concat([pd.read_csv(cost_csv(backbone, "latency", o), dtype={"pattern": str}) for o in OUTER_FOLDS])
    fo = pd.concat([pd.read_csv(cost_csv(backbone, "flops", o), dtype={"pattern": str}) for o in OUTER_FOLDS])
    for d in (lo, fo):
        d["pattern"] = d["pattern"].str.zfill(4)
    pats = sorted(lo["pattern"].unique(), key=lambda p: (-p.count("1"), p[T1C_I] == "0", p))
    Ln = lo.pivot_table(index="pattern", columns="label", values="batch1_median_ms").reindex(pats)
    Gn = fo.pivot_table(index="pattern", columns="label", values="gflops_per_patient_mean").reindex(pats)
    labels = [l for l in ["proposed_top_p", "proposed_top_k", "proposed_threshold"] + COMP + ["single_modality"]
              if l in Ln]
    with naskah():
        fig = Figure(figsize=(W, 4.6))
        axes = fig.subplots(2, 1, sharex=True)
        for label in labels:
            kw = dict(marker="o", markersize=2.5, lw=1.5 if label.startswith("proposed") else 0.9,
                      color=METHOD_COLOR[label], label=ML[label])
            axes[0].plot(range(len(pats)), Ln[label], **kw)
            axes[1].plot(range(len(pats)), Gn[label] / 1000, **kw)
        axes[0].set_ylabel(it("Latency") + " " + it("batch") + " 1 (ms)")
        axes[1].set_ylabel("GFLOPs per pasien (ribu)")
        sumbu_koma(axes[1], "y", 1)
        for ax, h in zip(axes, "ab"):
            ax.set_ylim(bottom=0); _panel(ax, h)
        axes[1].set_xticks(range(len(pats)), [pattern_label(p) for p in pats], rotation=60, ha="right", fontsize=7.5)
        axes[0].legend(loc="upper right", fontsize=7, ncol=2)
        fig.tight_layout(h_pad=0.6)
        return _save(fig, "cost_nested_by_pattern", backbone)


def cost_vs_experts(backbone):
    res = paths.results_dir(backbone)
    lat = pd.read_csv(res / "cost_latency.csv", dtype={"pattern": str})
    fp = pd.read_csv(res / "cost_flops.csv", dtype={"pattern": str})
    with naskah():
        fig = Figure(figsize=(W, 2.4))
        axes = fig.subplots(1, 2)
        urut = [l for l in MAIN if l in set(lat["label"])]
        for label, d in lat.set_index("label").loc[urut].reset_index().groupby("label", sort=False):
            axes[0].scatter(d["mean_experts"], d["batch1_median_ms"], s=22, color=METHOD_COLOR[label],
                            label=ML.get(label, label), edgecolor="white", lw=0.5)
        for label, d in fp.groupby("label"):
            axes[1].scatter(d["mean_experts"], d["gflops_per_patient_mean"] / 1000, s=22, color=METHOD_COLOR[label],
                            edgecolor="white", lw=0.5)
        axes[0].set_ylabel(it("Latency") + " " + it("batch") + " 1 (ms)")
        axes[1].set_ylabel("GFLOPs (ribu)")
        sumbu_koma(axes[1], "y", 1)
        for ax, h in zip(axes, "ab"):
            ax.set_xlabel("Rata-rata jumlah " + it("expert")); sumbu_koma(ax, "x"); _panel(ax, h)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=7, columnspacing=0.8)
        fig.tight_layout(rect=(0, 0.24, 1, 1), w_pad=1.0)
        return _save(fig, "cost_vs_experts", backbone)


# --------------------------------------------------------------------------------------------- router
def router_weights_by_pattern(backbone):
    d = pd.read_csv(_res(backbone) / "diagnostics_by_pattern.csv", dtype={"pattern": str})
    d = d[d["method"] == "proposed"].copy()
    d["pattern"] = d["pattern"].str.zfill(4)
    pats = _urut_pola(d["pattern"].unique())
    d = d.set_index("pattern").loc[pats]
    Wt = d[[f"mean_w_{m}" for m in MODALITIES]].to_numpy()
    with naskah():
        import matplotlib.pyplot as plt
        fig = Figure(figsize=(4.0, 3.9))
        ax = fig.subplots()
        tutup = np.array([[p[j] == "0" for j in range(len(MODALITIES))] for p in pats])
        cm = plt.get_cmap("Blues").copy(); cm.set_bad("#f2f2f2")
        im = ax.imshow(np.ma.array(Wt, mask=tutup), cmap=cm, vmin=0, vmax=1, aspect="auto")
        for i in range(len(pats)):
            for j in range(len(MODALITIES)):
                if tutup[i, j]:
                    ax.text(j, i, "–", ha="center", va="center", fontsize=8.5, color="#777777")
                else:
                    ax.text(j, i, koma(Wt[i, j], 2), ha="center", va="center", fontsize=8,
                            color="white" if Wt[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(MODALITIES)), MODALITIES); ax.xaxis.tick_top()
        ax.set_yticks(range(len(pats)), [pattern_label(p) for p in pats], fontsize=8)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
        cb.set_label("Rata-rata bobot " + it("router"))
        cb.ax.yaxis.set_major_formatter(viz.FuncFormatter(lambda v, _: koma(v, 1)))
        fig.tight_layout()
        return _save(fig, "router_weights_by_pattern", backbone)


def expert_count_hist(backbone):
    sw = pd.read_parquet(paths.predictions_file(backbone, "test", "proposed_sweep"))
    sw = sw[sw["rule"] == "top_p"]
    op = {o: load_json(paths.operating_points_json(backbone, o))["chosen"]["top_p"] for o in OUTER_FOLDS}
    sw = sw[np.isclose(sw["value"], sw["outer"].map(op))].copy()
    sw["n_exp"] = sw[[f"S_{m}" for m in MODALITIES]].sum(axis=1)
    sw["k"] = sw["pattern"].astype(str).str.zfill(4).str.count("1")
    tab = sw.groupby("k")["n_exp"].value_counts(normalize=True).unstack().fillna(0) \
            .reindex(columns=[1, 2, 3, 4], fill_value=0)
    me = sw.groupby("k")["n_exp"].mean()
    ks = [4, 3, 2, 1]
    with naskah():
        fig = Figure(figsize=(W, 2.2))
        ax = fig.subplots()
        left = np.zeros(len(ks))
        for n in (1, 2, 3, 4):
            v = tab.loc[ks, n].to_numpy()
            ax.barh(range(len(ks)), v, left=left, color=viz.COUNT_COLORS[n - 1], edgecolor="white", lw=0.8,
                    height=0.6, label=f"{n} " + it("expert"))
            for i, (l0, vv) in enumerate(zip(left, v)):
                if vv > 0.06:
                    ax.text(l0 + vv / 2, i, koma(100 * vv, 1) + "%", ha="center", va="center", fontsize=8,
                            color="white" if n >= 3 else INK)
            left += v
        ax.set_yticks(range(len(ks)), [f"{k} modalitas (rata-rata {koma(me[k], 2)})" for k in ks], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1); ax.set_xlabel("Proporsi prediksi"); sumbu_koma(ax, "x", 1)
        ax.grid(axis="y", visible=False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=4)
        fig.tight_layout()
        return _save(fig, "expert_count_hist", backbone)


EDA = {"a1_class_distribution": a1_class_distribution, "b6_intensity_nonuniformity": b6_intensity_nonuniformity,
       "c8_tumor_position": c8_tumor_position, "c9_anchor_coverage": c9_anchor_coverage}
PER_BACKBONE = {"performance_vs_experts": performance_vs_experts, "auc_by_pattern": auc_by_pattern,
                "noninferiority": noninferiority, "noninferiority_by_pattern": noninferiority_by_pattern,
                "cost_nested_by_pattern": cost_nested_by_pattern, "cost_vs_experts": cost_vs_experts,
                "router_weights_by_pattern": router_weights_by_pattern, "expert_count_hist": expert_count_hist}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--eda", action="store_true", help="buat juga gambar EDA (tidak bergantung backbone)")
    args = ap.parse_args(argv)
    todo = {**(EDA if args.eda else {}), **PER_BACKBONE}
    for name, fn in todo.items():
        if args.only and name not in args.only:
            continue
        p = fn() if name in EDA else fn(args.backbone)
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
