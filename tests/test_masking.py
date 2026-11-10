import torch

from src.common import PATTERNS, pattern_tensor
from src.inference.decision_rules import RULES, grid, select
from src.models.fusion import masked_softmax
from tests.helpers import make_inputs, make_method


def test_masking():
    """Bobot modalitas dengan c_i = 0 tepat 0 dan tidak pernah masuk S."""
    torch.manual_seed(0)
    s = torch.randn(64, 4) * 3
    for pat in PATTERNS:
        c = pattern_tensor(pat, 64, "cpu")
        w = masked_softmax(s, c)
        assert torch.all(w[c == 0] == 0)
        assert torch.allclose(w.sum(-1), torch.ones(64))
        for r in RULES:
            for v in grid(r):
                S = select(r, w, c, v)
                assert not (S & (c == 0)).any()


def test_masking_in_methods():
    h, center = make_inputs()
    for name in ("proposed_entropy", "post_expert_gating", "static_weight_gating"):
        m = make_method(name)
        for pat in PATTERNS:
            c = pattern_tensor(pat, h.shape[0], "cpu")
            out = m.predict(h, center, c)
            assert torch.all(out["w"][c == 0] == 0)
            assert not (out["S"] & (c == 0)).any()
