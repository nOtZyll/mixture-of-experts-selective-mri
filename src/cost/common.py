"""Persiapan pengukuran biaya (§14): konfigurasi yang diukur, backbone, dan citra pasien uji di RAM.

Model yang diukur: run 'final' dari cost.outer, default 'full' = final model (dilatih di seluruh pasien, nilai
operasional dari 5-fold CV seluruh data). Citra input: pasien uji outer fold cost.image_outer. Biaya per pasien
tidak bergantung pada pasien mana yang dipakai (arsitektur sama), hanya jumlah expert yang dijalankan; karena
final model pernah melihat pasien ini saat training, pengukuran ini hanya untuk biaya, bukan performa.

Biaya nested CV: model outer fold o (run 'final' outer o, nilai operasional outer o) diukur pada pasien uji outer
fold o sendiri (opsi --outer o di latency.py dan flops.py; image_outer otomatis = o). Kelima outer fold bersama
mencakup 495 pasien, pasangan langsung dari AUC nested CV. Hasilnya ditulis ke cost_outer/, tidak menimpa CSV
final model.
Tidak membaca feature cache (test_no_cache_in_cost).
"""
import numpy as np
import torch

from src import paths
from src.common import load_json
from src.config import CFG, FULL, M, parse_outer
from src.data.images import load_patient_images
from src.models.backbone import load_backbone
from src.models.checkpoints import load_method, selected_config

CCFG = CFG["cost"]
RUN = CCFG["run"]
OUTER = parse_outer(CCFG["outer"])
IMAGE_OUTER = int(CCFG["image_outer"])


def resolve(outer=None, image_outer=None):
    """(outer, image_outer). Default dari config; bila outer fold 0..4 dipilih, citranya pasien uji outer itu."""
    o = OUTER if outer is None else parse_outer(outer)
    if image_outer is not None:
        return o, int(image_outer)
    return o, (IMAGE_OUTER if o == FULL else int(o))


def cost_csv(backbone: str, kind: str, outer) -> "paths.Path":
    """kind 'latency' / 'flops'. Final model: results/{bb}/cost_{kind}.csv; outer o: results/{bb}/cost_outer/."""
    res = paths.results_dir(backbone)
    return res / f"cost_{kind}.csv" if outer == FULL else res / "cost_outer" / f"cost_{kind}_outer{outer}.csv"


def cost_configs(backbone: str, outer=OUTER) -> list[dict]:
    """Metode yang diusulkan pada nilai operasional ketiga aturan dan p = 1.0, plus seluruh pembanding."""
    chosen = load_json(paths.operating_points_json(backbone, outer))["chosen"]
    sel = selected_config(backbone, outer)
    cfgs = [{"label": f"proposed_{r}", "method": sel, "rule": r, "value": chosen[r]}
            for r in ("top_p", "top_k", "threshold")]
    cfgs.append({"label": "pre_execution_gating", "method": sel, "rule": "top_p", "value": 1.0})
    cfgs += [{"label": m, "method": m, "rule": None, "value": None}
             for m in ("post_expert_gating", "concat_fusion", "static_weight_gating", "single_modality")]
    return cfgs


def load_cost_backbones(backbone: str, device) -> list:
    """Backbone frozen: satu modul dipakai keempat expert."""
    return [load_backbone(backbone, device)] * M


def load_test_images(image_outer: int = IMAGE_OUTER):
    """Pasien uji outer fold image_outer sebagai tensor CPU float16: x (N, 4, K, 3, H, W), center (N, 4, H, W)."""
    pids = load_json(paths.splits_json())["outer"][image_outer]["test"]
    xs, cs = zip(*(load_patient_images(p) for p in pids))
    return pids, torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(cs))


def load_cost_method(backbone: str, name: str, device, outer=OUTER):
    method, _ = load_method(backbone, name, outer, RUN, device)
    return method
