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
from matplotlib.figure import Figure

from src import paths
from src.common import get_device, load_json, now, save_json, set_seed
from src.config import BACKBONES, CFG, CV_RUNS, MODALITIES, SEED, parse_outer
from src.models.checkpoints import load_stage3_meta, selected_config
from src.train.epochs import smooth
from src.viz import INK, INK2, METHOD_COLOR, METHOD_LABEL, MOD_COLOR, PALETTE
from src.viz import style as _style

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
    sizes = data["sizes"]
    fig = Figure(figsize=(4.2 * len(MODALITIES), 3.8))
    axes = fig.subplots(1, len(MODALITIES), sharey=True)
    for ax, m in zip(axes, MODALITIES):
        _style(ax)
        d = data["modalities"][m]
        x = np.arange(1, len(d["train"][0]) + 1)
        tr = np.mean(d["train"], 0)                       # train: rata-rata fold (ukuran train hampir sama)
        ev = _pooled(d["eval"], sizes)                    # eval: gabungan berbobot = loss seluruh pasien dev
        for c in d["eval"]:
            ax.plot(x, c, color=MOD_COLOR[m], alpha=0.18, linewidth=0.8)
        ax.plot(x, tr, color=INK2, linewidth=1.6, label="train (rata-rata 5 fold)")
        ax.plot(x, ev, color=MOD_COLOR[m], linewidth=1.6, label="validasi inner CV (gabungan)")
        ax.plot(x, smooth(ev), color=INK, linewidth=1, linestyle="--", label="validasi dihaluskan")
        e = d["epochs"]
        ax.axvline(e, color=PALETTE[7], linewidth=1, linestyle=":")
        ax.text(e, 0.97, f" epoch {e}", transform=ax.get_xaxis_transform(), fontsize=8, color=PALETTE[7], va="top")
        ax.set_title(f"expert {m}", color=INK)
        ax.set_xlabel("epoch", color=INK)
    axes[0].set_ylabel("weighted cross-entropy", color=INK)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"Tahap 2: kurva loss expert ({'final model' if outer == 'full' else f'outer {outer}'}; "
                 f"garis tipis = fold validasi)", color=INK)
    fig.tight_layout()
    fig.savefig(out / f"training_curves_stage2_{outer}.png", dpi=200)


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


def stage3_figure(backbone: str, outer, data: dict, out) -> None:
    sel = selected_config(backbone, outer)
    fig = Figure(figsize=(4.2 * len(data), 3.9))
    axes = fig.subplots(1, len(data))
    for ax, (name, d) in zip(axes, data.items()):
        _style(ax)
        col = METHOD_COLOR.get(name, PALETTE[0])
        xs = np.arange(1, len(d["smoothed"]) + 1)
        ax.plot(xs, d["smoothed"], color=col, linewidth=1, linestyle="--", label="L_val inner CV, seleksi epoch")
        xr = np.arange(1, len(d["cv_train"]) + 1)
        ax.plot(xr, d["cv_train"], color=INK2, linewidth=1.6, label="loss train run cv (rata-rata)")
        ax.plot(xr, d["cv_val"], color=col, linewidth=1.6, label="L_val run cv (rata-rata)")
        ax.plot(np.arange(1, len(d["final_train"]) + 1), d["final_train"], color=INK2, linewidth=1, linestyle=":",
                label="loss train run final")
        ax.axvline(d["epochs"], color=PALETTE[7], linewidth=1, linestyle=":")
        title = METHOD_LABEL.get(name, name) + (" (terpilih)" if name == sel else "")
        ax.set_title(title, color=INK, fontsize=10)
        ax.set_xlabel("epoch", color=INK)
    axes[0].set_ylabel("loss", color=INK)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"Tahap 3: kurva loss ({'final model' if outer == 'full' else f'outer {outer}'}; "
                 f"garis merah = epoch terpilih)", color=INK)
    fig.tight_layout()
    fig.savefig(out / f"training_curves_stage3_{outer}.png", dpi=200)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--outer", default="full")
    ap.add_argument("--recompute", action="store_true", help="ulang run Tahap 2 walaupun JSON sudah ada")
    args = ap.parse_args(argv)
    outer = parse_outer(args.outer)
    out = paths.figures_dir(args.backbone)
    out.mkdir(parents=True, exist_ok=True)
    stage2_figure(args.backbone, outer, stage2_curves(args.backbone, outer, args.recompute), out)
    stage3_figure(args.backbone, outer, stage3_data(args.backbone, outer), out)
    print(f"tersimpan: {out}/training_curves_stage2_{outer}.png, training_curves_stage3_{outer}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
