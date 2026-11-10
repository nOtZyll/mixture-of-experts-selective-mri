import numpy as np
import pytest
import torch

from src.common import set_seed
from src.losses.wce import class_weights
from src.models.expert import Expert
from src.train.epochs import choose_epochs, pooled_curve, smooth
from src.train.stage2_experts import fit_expert


def test_pooled_curve_weights_by_fold_size():
    curves = [[1.0, 0.0], [0.0, 1.0]]
    assert np.allclose(pooled_curve(curves, [3, 1]), [0.75, 0.25])


def test_choose_epochs_respects_min_index_and_smoothing():
    c = np.array([5, 4, 3, 2, 9, 1, 9, 2, 2, 2, 2], dtype=float)      # spike 1 di indeks 5 diredam
    sel = choose_epochs([c], [10], window=3)
    assert sel["index"] != 5 and sel["epochs"] == sel["index"] + 1
    assert choose_epochs([c], [10], window=1)["index"] == 5
    assert choose_epochs([c], [10], min_index=6, window=1)["index"] >= 6
    with pytest.raises(ValueError):
        choose_epochs([c], [10], min_index=len(c))


def test_at_cap_flag():
    assert choose_epochs([np.linspace(1, 0, 10)], [5], window=1)["at_cap"]


def test_smooth_keeps_length():
    assert len(smooth(np.arange(7.0), 5)) == 7


def test_fixed_epoch_refit_equals_curve_run():
    """Model yang dilatih ulang dengan jumlah epoch terpilih identik dengan keadaan run kurva pada epoch itu,
    jadi prediksi out-of-fold berasal dari model yang kurvanya dipakai memilih epoch (tanpa early stopping)."""
    g = torch.Generator().manual_seed(0)
    h, y = torch.randn(40, 8, generator=g), torch.tensor([0] * 10 + [1] * 30)
    h_ev, y_ev = torch.randn(12, 8, generator=g), torch.tensor([0] * 3 + [1] * 9)
    cw = class_weights(y)
    set_seed(0)
    a = Expert(8, 4)
    curve = fit_expert(a, h, y, cw, 3, h_ev, y_ev)
    set_seed(0)
    b = Expert(8, 4)
    fit_expert(b, h, y, cw, 3)
    assert len(curve) == 3
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.allclose(pa, pb)
