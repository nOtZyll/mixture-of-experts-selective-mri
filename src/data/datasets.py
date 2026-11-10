"""Pembaca feature cache untuk training dan evaluasi performa (§4).

DILARANG diimpor oleh src/cost/ dan src/inference/end_to_end.py (§14.1, test_no_cache_in_cost).
"""
import numpy as np
import pandas as pd
import torch

from src import paths
from src.config import backbone_dim
from src.data.images import load_router_inputs
from src.models.expert import aggregate_slices


def load_manifest(complete_only: bool = True) -> pd.DataFrame:
    m = pd.read_csv(paths.manifest_csv())
    if complete_only:
        m = m[m["complete"] == 1]
    return m.sort_values("pid").reset_index(drop=True)


def load_feature_cache(backbone: str, pids) -> np.ndarray:
    """(N, 4, K, d) float16 dari cache/feat/{backbone}/{pid}.npy."""
    return np.stack([np.load(paths.feat_file(backbone, p)) for p in pids])


class FeatureBank:
    """Seluruh pasien di memori (GPU bila tersedia).

    h()     (N, 4, d)          rata-rata K = 24 feature anchor per modalitas (§4); backbone frozen, sama untuk
                               semua run dan outer fold
    center  (N, 4, R, h, w)    input router multi-anchor (§6.3), float16
    y       (N,)
    """

    def __init__(self, backbone: str, device, with_centers: bool = True):
        m = load_manifest()
        self.backbone = backbone
        self.device = device
        self.pids = m["pid"].tolist()
        self.pid_to_idx = {p: i for i, p in enumerate(self.pids)}
        self.idh = m["idh"].tolist()
        self.y = torch.tensor(m["y"].to_numpy(), dtype=torch.long, device=device)
        self.center = torch.from_numpy(load_router_inputs(self.pids)).to(device) if with_centers else None
        self._h = None

    def h(self) -> torch.Tensor:
        if self._h is None:
            feats = load_feature_cache(self.backbone, self.pids)
            self._h = aggregate_slices(torch.from_numpy(feats)).to(self.device)
        return self._h

    @property
    def d(self) -> int:
        return backbone_dim(self.backbone)

    def __len__(self):
        return len(self.pids)

    def index(self, pids) -> torch.Tensor:
        return torch.tensor([self.pid_to_idx[p] for p in pids], dtype=torch.long, device=self.device)

    def run_index(self, run: dict) -> dict:
        return {k: self.index(run[k]) for k in ("train", "eval")}
