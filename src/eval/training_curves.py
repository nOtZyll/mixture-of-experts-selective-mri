"""Data kurva training Tahap 2 dan Tahap 3 (JSON), default final model (outer 'full'). Gambar naskahnya (Gambar 4.7
sampai 4.10 dan 4.12, outer 'sep') dibuat di notebook 13 bagian 7 dari JSON ini.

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

Output: outputs/results/{backbone}/training_curves/stage2_{outer}.json dan stage3_{outer}.json
Jalankan:  python -m src.eval.training_curves --backbone dinov2_vitb14 [--outer sep] [--recompute]
"""
import argparse
import sys

import numpy as np

from src import paths
from src.common import get_device, load_json, now, save_json, set_seed
from src.config import BACKBONES, CFG, CV_RUNS, MODALITIES, SEED, parse_outer
from src.models.checkpoints import load_stage3_meta, selected_config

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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--outer", default="full")
    ap.add_argument("--recompute", action="store_true", help="ulang run Tahap 2 walaupun JSON sudah ada")
    args = ap.parse_args(argv)
    outer = parse_outer(args.outer)
    stage2_curves(args.backbone, outer, args.recompute)
    print(f"tersimpan: {stage2_json(args.backbone, outer)}")
    js = paths.results_dir(args.backbone) / "training_curves" / f"stage3_{outer}.json"
    try:
        d3 = stage3_data(args.backbone, outer)
        save_json({"selected": selected_config(args.backbone, outer), "methods": d3}, js)
        print(f"tersimpan: {js}")
    except (FileNotFoundError, SystemExit):           # checkpoint tidak ada (misalnya laptop penulis): JSON lama dipakai
        print(f"checkpoint Tahap 3 tidak ada, memakai {js}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
