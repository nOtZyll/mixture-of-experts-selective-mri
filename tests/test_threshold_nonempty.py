import numpy as np
import torch

from src.common import PATTERNS, pattern_tensor
from src.inference.decision_rules import threshold
from src.models.fusion import masked_softmax


def test_threshold_nonempty():
    """Threshold tidak pernah menghasilkan himpunan kosong (contoh §12: w = [.3,.3,.2,.2], τ = .4)."""
    S = threshold(torch.tensor([[0.3, 0.3, 0.2, 0.2]]), torch.ones(1, 4), 0.4)
    assert S.sum().item() == 1

    torch.manual_seed(0)
    s = torch.randn(512, 4) * 2
    for pat in PATTERNS:
        c = pattern_tensor(pat, 512, "cpu")
        w = masked_softmax(s, c)
        for tau in np.linspace(0, 1, 101):
            S = threshold(w, c, float(tau))
            assert (S.sum(-1) >= 1).all()
            assert not (S & (c == 0)).any()
