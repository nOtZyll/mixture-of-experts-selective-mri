import json

import numpy as np
import torch

from src.config import CFG, M
from src.train.usefulness_targets import crossfit_logits
from src.tune.tpe_search import space_fingerprint


def test_crossfit_never_predicts_own_training_patient():
    """§9.4 v3: logit tiap pasien berasal dari expert yang dilatih TANPA pasien itu, tepat satu per modalitas."""
    n, d = 60, 5
    y = torch.tensor([0] * 15 + [1] * 45)
    h = torch.randn(n, M, d)
    h[:, :, 0] = torch.arange(n, dtype=torch.float).unsqueeze(1)          # kolom 0 = id pasien
    trained = []

    def recording_fit(expert, h_tr, y_tr, cw, epochs):
        trained.append(set(h_tr[:, 0].long().tolist()))
        call = len(trained) - 1
        with torch.no_grad():                                               # logit[0] = nomor pemanggilan
            expert.head.weight.zero_()
            expert.head.bias.copy_(torch.tensor([float(call), 0.0]))
        return expert

    logits, fold = crossfit_logits(h, y, [3] * M, n_folds=5, seed=0, d_a=4, fit=recording_fit)
    assert not torch.isnan(logits).any()
    assert len(trained) == 5 * M
    for p in range(n):
        for i in range(M):
            call = int(logits[p, i, 0].item())
            assert p not in trained[call], f"pasien {p} diprediksi oleh expert yang dilatih padanya"
    for k in range(5):                                                       # stratified
        assert (y.numpy()[fold == k] == 0).sum() == 3


def test_stage3_requires_crossfit_logits():
    """Metode yang diusulkan dengan target crossfit tidak boleh diam-diam kembali ke logit in-sample."""
    import pytest

    from src.train import stage3_routing as s3
    from tests.helpers import make_inputs
    from src.models.expert import ExpertSet

    if CFG["stage3"]["usefulness_target"] != "crossfit":
        pytest.skip("target kegunaan bukan crossfit")
    h, center = make_inputs(B=8)

    class Bank:
        device = "cpu"
        y = torch.tensor([0, 1] * 4)

    Bank.center = center
    idx = {"train": torch.arange(6), "eval": torch.arange(6, 8)}
    with pytest.raises(ValueError):
        s3.train_stage3("proposed_entropy", Bank, idx, h, ExpertSet(h.shape[-1], 6), s3.HP(lambda_use=1.0), epochs=1)


def test_fingerprint_covers_usefulness_target():
    """Study TPE putaran v2 (target in-sample) harus ditolak setelah target diganti."""
    fp = json.loads(space_fingerprint())
    assert fp["stage3"]["usefulness_target"] == CFG["stage3"]["usefulness_target"]
