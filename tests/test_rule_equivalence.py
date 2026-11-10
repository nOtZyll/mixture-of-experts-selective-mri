import torch

from src.common import PATTERNS
from src.eval.operating_point import assert_rule_equivalence, pattern_state, rule_output
from src.inference.decision_rules import REFERENCE_VALUE
from tests.helpers import make_inputs, make_method


def test_rule_equivalence():
    """§12.2: p = 1.0, k = 4, threshold 0 == seluruh expert tersedia, untuk ke-15 pola."""
    h, center = make_inputs()
    for seed in range(3):
        m = make_method(seed=seed)
        assert_rule_equivalence(m, h, center)
        for pat in PATTERNS:
            c, w, u = pattern_state(m, h, center, pat)
            dense = m.predict(h, center, c)["prob"]
            for rule, v in REFERENCE_VALUE.items():
                assert torch.allclose(rule_output(m, c, w, u, rule, v)["prob"], dense, atol=1e-5)
                assert torch.allclose(m.predict(h, center, c, rule, v)["prob"], dense, atol=1e-5)
