import optuna
import pytest
import torch

from src.common import PATTERNS, pattern_tensor
from src.inference.end_to_end import EndToEnd
from src.losses.usefulness import usefulness_loss, usefulness_target
from src.models.router import router_input
from src.tune.tpe_search import check_study_space, space_fingerprint
from tests.helpers import make_method


def test_usefulness_target_masked_and_normalized():
    torch.manual_seed(0)
    e = torch.randn(32, 4, 2)
    y = torch.randint(0, 2, (32,))
    for pat in PATTERNS:
        c = pattern_tensor(pat, 32, "cpu")
        q = usefulness_target(e, y, c, tau=0.25)
        assert torch.all(q[c == 0] == 0)
        assert torch.allclose(q.sum(-1), torch.ones(32), atol=1e-5)


def test_usefulness_prefers_correct_expert():
    """Expert yang memberi probabilitas tinggi pada kelas sebenarnya mendapat target lebih besar."""
    e = torch.tensor([[[0.0, 3.0], [3.0, 0.0], [0.0, 0.0], [0.0, 1.0]]])     # y = 1
    q = usefulness_target(e, torch.tensor([1]), torch.ones(1, 4), tau=0.5)
    assert q[0].argmax().item() == 0 and q[0, 1] < q[0, 2] < q[0, 3]
    w_good, w_bad = torch.tensor([[0.7, 0.05, 0.1, 0.15]]), torch.tensor([[0.05, 0.7, 0.1, 0.15]])
    c = torch.ones(1, 4)
    assert usefulness_loss(w_good, q, c) < usefulness_loss(w_bad, q, c)


def test_router_input_same_in_cache_and_end_to_end():
    """Input router dari cache (router_input pada x penuh) = input yang dibentuk end-to-end."""
    torch.manual_seed(0)
    x = torch.randn(2, 4, 24, 3, 16, 16).half()
    cached = router_input(x).float()
    pipe = EndToEnd(torch.nn.Identity(), make_method(), device="cpu")
    live = pipe._router_image(x).float()
    assert live.shape == cached.shape
    assert torch.allclose(live, cached, atol=1e-3)


def test_old_study_is_refused():
    """Study lama (tanpa sidik ruang pencarian) tidak boleh dilanjutkan diam-diam."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    old = optuna.create_study()
    old.optimize(lambda tr: tr.suggest_float("x", 0, 1), n_trials=1)
    with pytest.raises(SystemExit):
        check_study_space(old, "proposed_entropy")

    fresh = optuna.create_study()
    check_study_space(fresh, "proposed_entropy")                    # study baru: sidik dipasang
    fresh.optimize(lambda tr: tr.suggest_float("x", 0, 1), n_trials=1)
    assert fresh.user_attrs["space"] == space_fingerprint()
    check_study_space(fresh, "proposed_entropy")                    # melanjutkan study sendiri: boleh
