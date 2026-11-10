import torch

from src.common import PATTERNS, pattern_tensor
from src.inference.decision_rules import top_p
from src.models.fusion import masked_softmax


def test_top_p_tolerance():
    """p = 1.0 tidak pernah memilih modalitas yang tidak tersedia, walau jumlah kumulatif 0.9999999."""
    w = torch.tensor([[0.3333333, 0.3333333, 0.3333333, 0.0]])
    c = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    assert top_p(w, c, 1.0).tolist() == [[True, True, True, False]]

    torch.manual_seed(0)
    for _ in range(50):
        s = torch.randn(256, 4) * 5
        for pat in PATTERNS:
            c = pattern_tensor(pat, 256, "cpu")
            S = top_p(masked_softmax(s, c), c, 1.0)
            assert not (S & (c == 0)).any()
            assert (S.sum(-1) >= 1).all() and (S.sum(-1) <= c.sum(-1)).all()


def test_top_p_smallest_set():
    w = torch.tensor([[0.6, 0.25, 0.1, 0.05]])
    c = torch.ones(1, 4)
    assert top_p(w, c, 0.5).tolist() == [[True, False, False, False]]
    assert top_p(w, c, 0.6).tolist() == [[True, False, False, False]]
    assert top_p(w, c, 0.8).tolist() == [[True, True, False, False]]
    assert top_p(w, c, 0.9).tolist() == [[True, True, True, False]]
