"""Gambar kurva training Tahap 2 dan Tahap 3 untuk naskah (Bab IV), default final model (outer 'full').

Tahap 2 (expert): kurva WCE inner CV yang dipakai memilih jumlah epoch tersimpan di stage2/epochs.json, tetapi
WCE train tidak. Modul ini mengulang run inner Tahap 2 (feature cache, beberapa detik) dengan seed dan urutan
yang sama sambil merekam WCE train dan eval tiap epoch, lalu memeriksa bahwa kurva eval sama dengan yang
tersimpan (bukti pengulangan identik). Checkpoint tidak disentuh. Hasil disimpan sebagai JSON supaya gambar
bisa dibuat ulang tanpa melatih lagi.

Tahap 3 (routing dan pembanding): dibaca dari berkas yang sudah ada, tanpa training.
  - kurva L_val inner CV yang dipakai memilih epoch (sampai max_epochs): tuning/{config}.json (metode yang
    di-tuning, kurva gabungan yang dihaluskan) atau stage3/{metode}/epochs.json (concat, static);
  - loss train dan L_val per epoch dari riwayat checkpoint run cv0..cv4 (sampai epoch terpilih) dan loss train
    run final.
Loss train Tahap 3 dihitung pada pola ketersediaan acak dan memuat suku regularisasi (entropi, kegunaan), dan
pada curriculum hanya atas pasien yang sudah masuk pool. L_val = rata-rata WCE atas 15 pola tanpa regularisasi.
Keduanya tidak setara persis; yang dibaca adalah bentuk kurvanya.

Output: outputs/results/{backbone}/training_curves/stage2_{outer}.json
        outputs/figures/{backbone}/training_curves_stage2_{outer}.png, training_curves_stage3_{outer}.png
Jalankan:  python -m src.eval.training_curves --backbone dinov2_vitb14 [--outer full] [--recompute]
"""
import argparse
import sys

import numpy as np
from matplotlib.ticker import MaxNLocator
from matplotlib.figure import Figure

from src import paths
from src.common import get_device, load_json, now, save_json, set_seed
from src.config import BACKBONES, CFG, CV_RUNS, MODALITIES, SEED, parse_outer
from src.models.checkpoints import load_stage3_meta, selected_config
from src.train.epochs import smooth
from src.viz import INK, INK2, METHOD_COLOR, METHOD_LABEL_NASKAH as METHOD_LABEL, MOD_COLOR, PALETTE
from src.viz import NASKAH_DPI, NASKAH_W, it, naskah, sumbu_koma

STAGE3_METHODS = ("proposed_entropy", "proposed_curriculum", "post_expert_gating", "concat_fusion",
                  "static_weight_gating")
TUNED = ("proposed_entropy", "proposed_curriculum", "post_expert_gating")


def stage2_json(backbone: str, outer):
    return paths.results_dir(backbone) / "training_curves" / f"stage2_{outer}.json"


def stage2_curves(backbone: str, outer, recompute: bool = False) -> dict:
    """Kurva WCE train dan eval run inner cv0..cv4 per modalitas (diulang dari feature cache)."""
    path = stage2_json(backbone, outer)
    if path.exists() and not recompute:
        return load_json(path)
    import torch  # noqa: F401  (impor berat hanya bila perlu melatih)
    from src.data.datasets import FeatureBank
    from src.data.splits import get_run, load_splits
    from src.losses.wce import class_weights
    from src.models.expert import Expert
    from src.train.stage2_experts import S2, fit_expert

    stored = load_json(paths.stage2_epochs_json(backbone, outer))
    bank = FeatureBank(backbone, get_device(), with_centers=False)
    splits = load_splits()
    h, d_a = bank.h(), CFG["model"]["d_a"]
    out = {"created": now(), "backbone": backbone, "outer": outer, "sizes": [], "modalities": {}}
    tr_c = {m: [] for m in MODALITIES}
    ev_c = {m: [] for m in MODALITIES}
    for run in CV_RUNS:                                  # urutan dan seed sama dengan select_epochs
        idx = bank.run_index(get_run(splits, outer, run))
        tr, ev = idx["train"], idx["eval"]
        cw = class_weights(bank.y[tr]).to(bank.device)
        out["sizes"].append(len(ev))
        for i, m in enumerate(MODALITIES):
            set_seed(SEED)
            expert = Expert(bank.d, d_a).to(bank.device)
            train_curve = []
            ev_c[m].append(fit_expert(expert, h[tr, i], bank.y[tr], cw, S2["max_epochs"], h[ev, i], bank.y[ev],
                                      train_curve=train_curve))
            tr_c[m].append(train_curve)
    for m in MODALITIES:
        diff = float(np.max(np.abs(np.array(ev_c[m]) - np.array(stored["modalities"][m]["per_fold"]))))
        out["modalities"][m] = {"train": tr_c[m], "eval": ev_c[m], "epochs": stored["modalities"][m]["epochs"],
                                "smoothed": stored["modalities"][m]["smoothed"], "max_abs_diff_vs_stored": diff}
        print(f"  {m:<5} selisih maks kurva eval terhadap epochs.json: {diff:.2e}")
    save_json(out, path)
    return out


def _pooled(curves, sizes) -> np.ndarray:
    c, w = np.asarray(curves, float), np.asarray(sizes, float)
    return (c * w[:, None]).sum(0) / w.sum()


def stage2_figure(backbone: str, outer, data: dict, out) -> None:
    """Kurva loss Tahap 2 per expert (2 x 2 panel), gaya naskah."""
    sizes = data["sizes"]
    with naskah():
        fig = Figure(figsize=(NASKAH_W, 4.1))
        axes = fig.subplots(2, 2, sharex=True, sharey=True).ravel()
        for k, (ax, m) in enumerate(zip(axes, MODALITIES)):
            d = data["modalities"][m]
            x = np.arange(1, len(d["train"][0]) + 1)
            tr = np.mean(d["train"], 0)
            ev = _pooled(d["eval"], sizes)
            for c in d["eval"]:
                ax.plot(x, c, color=MOD_COLOR[m], alpha=0.18, lw=0.6)
            ax.plot(x, tr, color=INK2, lw=1.1, label=it("Training loss") + " (rata-rata 5 " + it("fold") + ")")
            ax.plot(x, ev, color=MOD_COLOR[m], lw=1.1, label=it("Validation loss") + " (gabungan 5 " + it("fold") + ")")
            ax.plot(x, smooth(ev), color=INK, lw=0.9, ls="--", label="Rata-rata 5 " + it("epoch"))
            e = d["epochs"]
            ax.axvline(e, color=PALETTE[7], lw=0.8, ls=":")
            ax.text(e, 0.96, " " + it("Epoch") + f" {e}", transform=ax.get_xaxis_transform(), fontsize=8,
                    color=PALETTE[7], va="top")
            ax.set_title(f"({'abcd'[k]}) " + it("Expert") + f" {m}", loc="left", fontsize=9)
            sumbu_koma(ax, "y", 1)
        for ax in axes[2:]:
            ax.set_xlabel(it("Epoch"))
        for ax in axes[::2]:
            ax.set_ylabel(it("Weighted cross-entropy"))
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), fontsize=7.5, columnspacing=1.0)
        fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.6, w_pad=0.8)
        fig.savefig(out / f"training_curves_stage2_{outer}.png", dpi=NASKAH_DPI, bbox_inches="tight", pad_inches=0.03)


def stage2_expert_figures(backbone: str, outer, data: dict, out) -> list:
    """Kurva loss Tahap 2, satu gambar per expert (arahan pembimbing 1 Des 2026), gaya naskah.
    Garis tipis = validation loss setiap inner fold; garis titik = epoch terpilih."""
    sizes = data["sizes"]
    saved = []
    for m in MODALITIES:
        d = data["modalities"][m]
        x = np.arange(1, len(d["train"][0]) + 1)
        tr = np.mean(d["train"], 0)
        ev = _pooled(d["eval"], sizes)
        e = d["epochs"]
        with naskah():
            fig = Figure(figsize=(NASKAH_W, 1.9))
            ax = fig.subplots()
            for j, c in enumerate(d["eval"]):
                ax.plot(x, c, color=MOD_COLOR[m], alpha=0.22, lw=0.6,
                        label=(it("Validation loss") + " setiap " + it("fold")) if j == 0 else None)
            ax.plot(x, tr, color=INK2, lw=1.1, label=it("Training loss"))
            ax.plot(x, ev, color=MOD_COLOR[m], lw=1.1, label=it("Validation loss") + " gabungan")
            ax.plot(x, smooth(ev), color=INK, lw=0.9, ls="--", label="Rata-rata 5 " + it("epoch"))
            ax.axvline(e, color=PALETTE[7], lw=0.9, ls=":", label=it("Epoch") + " terpilih")
            ax.text(e, 0.97, " " + str(e), transform=ax.get_xaxis_transform(), fontsize=8, color=PALETTE[7], va="top")
            ax.set_xlim(0, len(x) + 1)
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))   # tick 0,2 / 0,5 bukan 0,25
            ax.set_xlabel(it("Epoch"))
            ax.set_ylabel(it("Loss"))
            sumbu_koma(ax, "y", 1)
            h, lab = ax.get_legend_handles_labels()
            fig.legend(h, lab, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), fontsize=7.5, handlelength=1.4,
                       columnspacing=0.9, borderaxespad=0.0)
            fig.tight_layout(rect=(0, 0, 1, 0.87), pad=0.3)
            path = out / f"training_curves_stage2_{outer}_{m}.png"
            fig.savefig(path, dpi=NASKAH_DPI, bbox_inches="tight", pad_inches=0.03)
            saved.append(path)
    return saved


def stage3_data(backbone: str, outer) -> dict:
    """Kurva seleksi epoch dan riwayat run tiap metode Tahap 3 (tanpa training)."""
    res = {}
    for name in STAGE3_METHODS:
        if name in TUNED:
            j = load_json(paths.tuning_json(backbone, outer, name))
            sel = {"smoothed": j["best_curve"], "epochs": int(j["best_epochs"]), "pooled": None}
        else:
            j = load_json(paths.stage3_epochs_json(backbone, outer, name))
            sel = {"smoothed": j["smoothed"], "epochs": int(j["epochs"]), "pooled": j["pooled"]}
        hist = [load_stage3_meta(backbone, outer, name, r)["history"] for r in CV_RUNS]
        final = load_stage3_meta(backbone, outer, name, "final")["history"]
        res[name] = {**sel,
                     "cv_train": np.mean([[h["train_loss"] for h in hh] for hh in hist], 0).tolist(),
                     "cv_val": np.mean([[h["L_val"] for h in hh] for hh in hist], 0).tolist(),
                     "final_train": [h["train_loss"] for h in final]}
    return res


def stage3_figure(backbone: str, outer, data: dict, out, sel: str | None = None) -> None:
    """Kurva loss Tahap 3 (2 x 2 panel): ketiga pembanding lalu konfigurasi metode yang diusulkan yang terpilih,
    gaya naskah. Garis titik merah = epoch terpilih."""
    sel = sel or selected_config(backbone, outer)
    urut = ["concat_fusion", "post_expert_gating", "static_weight_gating", sel]
    data = {n: data[n] for n in urut}
    with naskah():
        fig = Figure(figsize=(NASKAH_W, 3.0))
        axes = fig.subplots(2, 2, sharex=True).ravel()
        for k, (ax, (name, d)) in enumerate(zip(axes, data.items())):
            col = METHOD_COLOR.get(name, PALETTE[0])
            xs = np.arange(1, len(d["smoothed"]) + 1)
            ax.plot(xs, d["smoothed"], color=INK, lw=0.9, ls="--", label="Rata-rata 5 " + it("epoch") + " gabungan")
            xr = np.arange(1, len(d["cv_train"]) + 1)
            ax.plot(xr, d["cv_train"], color=INK2, lw=1.1, label=it("Training loss"))
            ax.plot(xr, d["cv_val"], color=col, lw=1.1, label=it("Validation loss"))
            ax.plot(np.arange(1, len(d["final_train"]) + 1), d["final_train"], color=INK2, lw=0.8, ls=":",
                    label=it("Training loss") + " " + it("final model"))
            ax.axvline(d["epochs"], color=PALETTE[7], lw=0.8, ls=":", label=it("Epoch") + " terpilih")
            ax.text(d["epochs"], 0.97, " " + str(d["epochs"]), transform=ax.get_xaxis_transform(), fontsize=7.5,
                    color=PALETTE[7], va="top")
            nama = "Metode yang diusulkan" if name == sel else METHOD_LABEL.get(name, name)
            ax.set_title(f"({'abcd'[k]}) " + nama, loc="left", fontsize=8.5)
            ax.set_xlim(0, len(xs) + 1)
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
            sumbu_koma(ax, "y", 1)
            ax.tick_params(labelsize=7.5)
        for ax in axes[2:]:
            ax.set_xlabel(it("Epoch"), fontsize=8.5)
        for ax in axes[::2]:
            ax.set_ylabel(it("Loss"), fontsize=8.5)
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), fontsize=7.5, columnspacing=1.0,
                   handlelength=1.5)
        fig.tight_layout(rect=(0, 0.11, 1, 1), h_pad=0.3, w_pad=0.8)
        fig.savefig(out / f"training_curves_stage3_{outer}.png", dpi=NASKAH_DPI, bbox_inches="tight", pad_inches=0.03)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--outer", default="full")
    ap.add_argument("--recompute", action="store_true", help="ulang run Tahap 2 walaupun JSON sudah ada")
    ap.add_argument("--stage2-only", action="store_true", help="hanya gambar Tahap 2 (dari JSON kurva)")
    args = ap.parse_args(argv)
    outer = parse_outer(args.outer)
    out = paths.figures_dir(args.backbone)
    out.mkdir(parents=True, exist_ok=True)
    curves = stage2_curves(args.backbone, outer, args.recompute)
    stage2_figure(args.backbone, outer, curves, out)
    stage2_expert_figures(args.backbone, outer, curves, out)
    print(f"tersimpan: {out}/training_curves_stage2_{outer}.png, training_curves_stage2_{outer}_<modalitas>.png")
    if args.stage2_only:
        return 0
    js = paths.results_dir(args.backbone) / "training_curves" / f"stage3_{outer}.json"
    try:
        d3 = stage3_data(args.backbone, outer)
        save_json({"selected": selected_config(args.backbone, outer), "methods": d3}, js)
    except (FileNotFoundError, SystemExit):           # checkpoint tidak ada (misalnya laptop penulis): pakai JSON
        print(f"checkpoint Tahap 3 tidak ada, memakai {js}")
    j3 = load_json(js)
    stage3_figure(args.backbone, outer, j3["methods"], out, j3["selected"])
    print(f"tersimpan: {out}/training_curves_stage3_{outer}.png, {js}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
