import torch
import torch.nn as nn

from src.common import PATTERNS, pattern_tensor
from src.inference.end_to_end import EndToEnd
from tests.helpers import D, make_method

HW = 8


def _fake_backbone():
    torch.manual_seed(0)
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * HW * HW, D))


def test_skip_is_real():
    """Backbone dipanggil tepat |S| kali per pasien (batch 1), dihitung dengan forward hook."""
    backbone = _fake_backbone()
    calls = []
    backbone.register_forward_hook(lambda mod, inp, out: calls.append(inp[0].shape[0]))
    g = torch.Generator().manual_seed(0)
    x = torch.randn(6, 4, 16, 3, HW, HW, generator=g).half()
    center = torch.randn(6, 4, HW, HW, generator=g).half()

    for name, rules in (("proposed_entropy", [(None, None), ("top_p", 0.5), ("top_k", 1), ("threshold", 0.3)]),
                        ("post_expert_gating", [(None, None)]), ("concat_fusion", [(None, None)]),
                        ("single_modality", [(None, None)])):
        method = make_method(name)
        for rule, value in rules:
            pipe = EndToEnd(backbone, method, rule, value, device="cpu")
            for pat in PATTERNS:
                c = pattern_tensor(pat, 6, "cpu")
                for i in range(6):
                    calls.clear()
                    prob, S = pipe(x[i: i + 1], center[i: i + 1], c[i: i + 1])
                    assert len(calls) == int(S.sum()), (name, rule, pat)
                    assert all(n == 16 for n in calls)                   # 16 slice satu modalitas per panggilan
                    assert not (S & (c[i: i + 1] == 0)).any()
