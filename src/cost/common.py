"""Persiapan pengukuran biaya (§14): konfigurasi yang diukur, backbone, dan citra pasien uji di RAM.

Model refit (run 'final') outer fold cost.outer, pasien uji outer fold itu. Biaya per pasien tidak bergantung
pada outer fold mana yang dipakai (arsitektur sama), hanya jumlah expert yang dijalankan.
Tidak membaca feature cache (test_no_cache_in_cost).
"""
import numpy as np
import torch

from src import paths
from src.common import load_json
from src.config import CFG, M
from src.data.images import load_patient_images
from src.models.backbone import load_backbone
from src.models.checkpoints import load_method, selected_config

CCFG = CFG["cost"]
RUN = CCFG["run"]
OUTER = int(CCFG["outer"])


def cost_configs(backbone: str) -> list[dict]:
    """Metode yang diusulkan pada nilai operasional ketiga aturan dan p = 1.0, plus seluruh pembanding."""
    chosen = load_json(paths.operating_points_json(backbone, OUTER))["chosen"]
    sel = selected_config(backbone, OUTER)
    cfgs = [{"label": f"proposed_{r}", "method": sel, "rule": r, "value": chosen[r]}
            for r in ("top_p", "top_k", "threshold")]
    cfgs.append({"label": "pre_execution_gating", "method": sel, "rule": "top_p", "value": 1.0})
    cfgs += [{"label": m, "method": m, "rule": None, "value": None}
             for m in ("post_expert_gating", "concat_fusion", "static_weight_gating", "single_modality")]
    return cfgs


def load_cost_backbones(backbone: str, device) -> list:
    """Backbone frozen: satu modul dipakai keempat expert."""
    return [load_backbone(backbone, device)] * M


def load_test_images():
    """Pasien uji outer fold OUTER sebagai tensor CPU float16: x (N, 4, K, 3, H, W), center (N, 4, H, W)."""
    pids = load_json(paths.splits_json())["outer"][OUTER]["test"]
    xs, cs = zip(*(load_patient_images(p) for p in pids))
    return pids, torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(cs))


def load_cost_method(backbone: str, name: str, device):
    method, _ = load_method(backbone, name, OUTER, RUN, device)
    return method
