"""Pemilihan backbone utama lewat CV di train holdout (frozen DINOv2 vs DINOv2 + LoRA per modalitas).

Aturan (ditetapkan sebelum hasil, konsisten dengan TPE dan pemilihan konfigurasi): backbone dengan rata-rata
L_val 5 fold CV terendah untuk konfigurasi metode yang diusulkan yang terpilih pada backbone itu. AUC
out-of-fold (Pre-Execution Gating, kondisi lengkap dan rata-rata 15 pola) dilaporkan sebagai informasi.
Test holdout tidak pernah dipakai di sini; skrip menolak berjalan bila prediksi test kandidat sudah ada.

Output: outputs/selection/backbone.json
Jalankan:  python -m src.eval.select_backbone
"""
import argparse
import sys

import numpy as np

from src import paths
from src.common import FULL_PATTERN, load_json, now, pattern_str, save_json
from src.config import CFG
from src.train.stage3_routing import cv_l_val


def cv_auc(backbone: str) -> dict:
    from src.eval.metrics import auc_rows, load_predictions
    p = paths.predictions_file(backbone, "cv", "proposed")
    if not p.exists():
        return {}
    d = load_predictions(backbone, "cv", "proposed").query("rule == 'none'")
    aucs = {pat: float(auc_rows(g["y"].to_numpy()[None], g["prob1"].to_numpy()[None])[0])
            for pat, g in d.groupby("pattern")}
    return {"auc_full": aucs[pattern_str(FULL_PATTERN)], "auc_mean15": float(np.mean(list(aucs.values())))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", nargs="+", default=CFG["main_candidates"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    touched = [b for b in args.candidates if any(paths.predictions_dir(b, "test").glob("*.parquet"))]
    if touched and not args.force:
        raise SystemExit(f"Prediksi test sudah ada untuk {touched}; backbone harus dipilih sebelum test disentuh.")

    cand = {}
    for b in args.candidates:
        sel_path = paths.selection_json(b)
        if not sel_path.exists():
            raise SystemExit(f"{sel_path} belum ada: Tahap 3 + pemilihan konfigurasi untuk {b} belum selesai.")
        cfg = load_json(sel_path)["selected"]
        cand[b] = {"config": cfg, "L_val_cv": cv_l_val(b, cfg), **cv_auc(b)}
        print(f"{b:<15} konfigurasi {cfg:<20} L_val CV {cand[b]['L_val_cv']['mean']:.4f}  "
              + "  ".join(f"{k} {v:.3f}" for k, v in cand[b].items() if k.startswith("auc")))
    selected = min(cand, key=lambda b: cand[b]["L_val_cv"]["mean"])
    save_json({"created": now(), "selected": selected, "candidates": cand,
               "rule": "rata-rata L_val 5 fold CV konfigurasi terpilih; lebih rendah terpilih"},
              paths.backbone_selection_json())
    print(f"\nbackbone utama terpilih: {selected}  -> {paths.backbone_selection_json()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
