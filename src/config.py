"""Pemuat configs/base.yaml dan konstanta yang dipakai seluruh modul.

Nested CV: OUTER_FOLDS = fold luar (tiap pasien tepat sekali menjadi pasien uji). Di dalam setiap outer fold,
run cv0..cv4 = inner CV di data pengembangan (pemilihan), run final = refit di seluruh data pengembangan,
dievaluasi pada pasien uji outer fold itu.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "base.yaml"


def load_config(path=CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = load_config()
MODALITIES = tuple(CFG["modalities"])
M = len(MODALITIES)
T1C = MODALITIES.index("T1c")
BACKBONES = tuple(CFG["backbones"])
MAIN_BACKBONE = CFG["main_backbone"]
SEED = int(CFG["seeds"]["train"])
N_OUTER = int(CFG["split"]["n_outer_folds"])
N_INNER = int(CFG["split"]["n_inner_folds"])
OUTER_FOLDS = tuple(range(N_OUTER))
CV_RUNS = tuple(f"cv{k}" for k in range(N_INNER))      # inner CV di dalam satu outer fold
FINAL_RUN = "final"                                     # refit di data pengembangan outer fold
ALL_RUNS = CV_RUNS + (FINAL_RUN,)

# Final model: prosedur pemilihan yang sama dengan setiap outer fold, dijalankan pada SELURUH pasien
# (5-fold CV di seluruh data untuk pemilihan, lalu refit di seluruh data). Tidak punya pasien uji;
# performanya diperkirakan oleh nested CV. Dipakai seperti outer fold dengan kunci FULL.
FULL = "full"

# Pemeriksaan test set terpisah (arahan pembimbing 1 Des 2026): 99 pasien test holdout disisihkan sejak awal,
# prosedur pemilihan yang sama (5-fold CV) dijalankan pada 396 pasien sisanya, lalu final model dilatih dengan
# early stopping dan diuji sekali pada 99 pasien itu. Dipakai seperti outer fold dengan kunci SEP.
SEP = "sep"


def parse_outer(value):
    """Kunci outer fold dari CLI / notebook: bilangan 0..N_OUTER-1 atau 'full' (final model)."""
    if str(value) in (FULL, SEP):
        return str(value)
    o = int(value)
    if o not in OUTER_FOLDS:
        raise ValueError(f"outer fold {value} tidak ada (0..{N_OUTER - 1}, '{FULL}', atau '{SEP}')")
    return o


def outer_offset(outer) -> int:
    """Offset seed per outer fold (sampler TPE, inner split): o untuk outer fold, N_OUTER untuk final model,
    N_OUTER + 1 untuk test set terpisah."""
    if outer == SEP:
        return N_OUTER + 1
    return N_OUTER if outer == FULL else int(outer)


def backbone_dim(backbone: str) -> int:
    return CFG["backbones"][backbone]["dim"]


def base_backbone(backbone: str) -> str:
    """Model yang dimuat."""
    return CFG["backbones"][backbone]["base"]
