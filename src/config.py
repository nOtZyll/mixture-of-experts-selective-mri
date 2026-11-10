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


def backbone_dim(backbone: str) -> int:
    return CFG["backbones"][backbone]["dim"]


def base_backbone(backbone: str) -> str:
    """Model yang dimuat."""
    return CFG["backbones"][backbone]["base"]
