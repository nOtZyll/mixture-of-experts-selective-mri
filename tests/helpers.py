"""Model sintetis kecil untuk tes (tanpa data, tanpa GPU)."""
import torch

from src.common import set_seed
from src.config import CFG
from src.models.expert import ExpertSet
from src.models.methods import build_method

D, D_A, HW = 8, 6, 16
R = CFG["model"]["router"]["n_anchors"]


def make_method(name="proposed_entropy", seed=0, d=D, d_a=D_A):
    set_seed(seed)
    experts = ExpertSet(d, d_a)
    return build_method(name, experts, {"p_gate": 0.0}).eval()


def make_inputs(B=24, d=D, hw=HW, seed=1):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(B, 4, d, generator=g)
    center = torch.randn(B, 4, R, hw, hw, generator=g)          # input router multi-anchor
    return h, center
