"""Seluruh path berkas input dan output (technical.md §19).

Artefak model dan pemilihan disimpan per outer fold: .../outer{o}/... ; final model memakai .../full/...
Prediksi disimpan per set:
  inner         prediksi out-of-fold inner CV (run cv0..cv4 tiap outer fold), dasar seluruh pemilihan
  test          prediksi model refit tiap outer fold pada pasien ujinya; gabungan kelima outer fold = seluruh pasien
  final_inner   prediksi out-of-fold 5-fold CV seluruh data (run cv0..cv4 final model), dasar pemilihan final model
  holdout_val   pemeriksaan train/val/test: seluruh kandidat pada validation set
  holdout_test  pemeriksaan train/val/test: kandidat terpilih tiap metode pada test set
  sep_inner     test set terpisah: prediksi out-of-fold 5-fold CV pada 396 pasien (dasar nilai operasional)
  sep_refit     test set terpisah: model refit 396 pasien dengan jumlah epoch tetap, pada 99 pasien test
  sep_test      test set terpisah: final model early stopping (train 316, val 80), pada 99 pasien test
"""
from pathlib import Path

from src.config import CFG, FULL, ROOT, SEP

PRED_SETS = ("inner", "test", "final_inner", "holdout_val", "holdout_test", "sep_inner", "sep_refit", "sep_test")
HOLDOUT = "holdout"


def _p(key: str) -> Path:
    return ROOT / CFG["paths"][key]


def outer_name(outer) -> str:
    return outer if outer in (FULL, SEP) else f"outer{int(outer)}"


def inner_set(outer) -> str:
    """Set prediksi out-of-fold yang menjadi dasar pemilihan outer fold ini."""
    if outer == SEP:
        return "sep_inner"
    return "final_inner" if outer == FULL else "inner"


def data_dir() -> Path:
    return _p("data_dir")


def metadata_csv() -> Path:
    return _p("metadata")


def manifest_csv() -> Path:
    return _p("manifest")


def splits_json() -> Path:
    return _p("splits")


def img_cache_dir() -> Path:
    return _p("cache_img")


def img_file(pid: str) -> Path:
    return img_cache_dir() / f"{pid}.npz"


def router_cache() -> Path:
    return _p("cache_router")


def feat_dir(backbone: str) -> Path:
    """Backbone frozen: satu cache untuk semua run dan outer fold."""
    return _p("cache_feat") / backbone


def feat_file(backbone: str, pid: str) -> Path:
    return feat_dir(backbone) / f"{pid}.npy"


def outputs() -> Path:
    return _p("outputs")


def audit_dir() -> Path:
    return outputs() / "audit"


def preprocess_dir() -> Path:
    return outputs() / "preprocess"


def _ckpt(backbone: str, outer: int) -> Path:
    return outputs() / "checkpoints" / backbone / outer_name(outer)


def stage2_ckpt(backbone: str, outer: int, run: str) -> Path:
    return _ckpt(backbone, outer) / "stage2" / f"{run}.pt"


def stage2_epochs_json(backbone: str, outer: int) -> Path:
    """Kurva inner CV gabungan dan jumlah epoch terpilih tiap modalitas (Tahap 2)."""
    return _ckpt(backbone, outer) / "stage2" / "epochs.json"


def usefulness_file(backbone: str, outer: int, run: str) -> Path:
    """Logit expert cross-fit pasien train run itu, untuk target loss kegunaan (§9.4)."""
    return _ckpt(backbone, outer) / "usefulness" / f"{run}.npz"


def stage3_ckpt(backbone: str, outer: int, method: str, run: str) -> Path:
    return _ckpt(backbone, outer) / "stage3" / method / f"{run}.pt"


def stage3_epochs_json(backbone: str, outer: int, method: str) -> Path:
    """Kurva inner CV dan epoch terpilih untuk metode yang tidak di-tuning (concat, static)."""
    return _ckpt(backbone, outer) / "stage3" / method / "epochs.json"


def tuning_json(backbone: str, outer: int, config: str) -> Path:
    return outputs() / "tuning" / backbone / outer_name(outer) / f"{config}.json"


def tuning_db(backbone: str, outer: int) -> Path:
    return outputs() / "tuning" / backbone / outer_name(outer) / "optuna.db"


def selection_json(backbone: str, outer: int) -> Path:
    """Konfigurasi anti-collapse terpilih (entropy / curriculum) untuk outer fold ini."""
    return outputs() / "selection" / backbone / f"{outer_name(outer)}.json"


def operating_points_json(backbone: str, outer: int) -> Path:
    return outputs() / "operating_points" / backbone / f"{outer_name(outer)}.json"


def specialization_json(backbone: str, outer: int) -> Path:
    return outputs() / "results" / backbone / "stage2" / f"{outer_name(outer)}_specialization.json"


def final_model_json(backbone: str) -> Path:
    """Ringkasan final model: konfigurasi, hyperparameter, epoch, nilai operasional, dan kestabilannya."""
    return outputs() / "results" / backbone / "final_model" / "final_model.json"


def holdout_ckpt_dir(backbone: str, candidate: int) -> Path:
    """Pemeriksaan train/val/test: model kandidat dari konfigurasi outer fold `candidate`."""
    return outputs() / "checkpoints" / backbone / HOLDOUT / f"candidate{int(candidate)}"


def sep_es_dir(backbone: str) -> Path:
    """Test set terpisah: final model early stopping (expert, model Tahap 3, kurva early stopping)."""
    return outputs() / "checkpoints" / backbone / SEP / "early_stopping"


def predictions_root() -> Path:
    return outputs() / "predictions"


def predictions_dir(backbone: str, split_set: str) -> Path:
    """split_set: salah satu PRED_SETS (lihat docstring modul)."""
    assert split_set in PRED_SETS, split_set
    return predictions_root() / backbone / split_set


def predictions_file(backbone: str, split_set: str, method: str) -> Path:
    return predictions_dir(backbone, split_set) / f"{method}.parquet"


def results_dir(backbone: str, split_set: str | None = None) -> Path:
    d = outputs() / "results" / backbone
    return d / split_set if split_set else d


def figures_dir(backbone: str) -> Path:
    return outputs() / "figures" / backbone


def rel(path: Path) -> str:
    """Path relatif terhadap root proyek, gaya POSIX, untuk disimpan di manifest."""
    p = Path(path).resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()
