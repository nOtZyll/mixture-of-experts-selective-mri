import inspect
import math

import torch

from src.losses.entropy import entropy_of_mean_weight, entropy_regularized_loss, mean_patient_entropy
from src.train import stage3_routing


def test_entropy_form():
    """H̄ dan H(w̄) berbeda; loss memakai H̄ dengan tanda positif."""
    w = torch.tensor([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    c = torch.ones(2, 4)
    assert mean_patient_entropy(w, c).item() < 1e-6
    assert abs(entropy_of_mean_weight(w).item() - math.log(2)) < 1e-6

    wu = torch.full((3, 4), 0.25)
    l_wce = torch.tensor(0.7)
    loss = entropy_regularized_loss(l_wce, wu, torch.ones(3, 4), beta=0.1)
    assert abs((loss - l_wce).item() - 0.1 * math.log(4)) < 1e-6      # + β · H̄, bukan minus


def test_entropy_only_over_available():
    w = torch.tensor([[0.5, 0.5, 0.0, 0.0]])
    c = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    assert abs(mean_patient_entropy(w, c).item() - math.log(2)) < 1e-6


def test_stage3_uses_patient_entropy():
    src = inspect.getsource(stage3_routing)
    assert "entropy_regularized_loss" in src
    assert "entropy_of_mean_weight" not in src
