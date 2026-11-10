"""Indeks slice ditentukan brain mask, bukan modalitas tertentu.

Tafsiran tes: (1) layout (anchor, z_c, bbox) hanya fungsi dari mask, sehingga mengubah intensitas satu
modalitas tidak mengubahnya; (2) modalitas yang dihilangkan (diganti nol pada input router saat
evaluasi pola) tidak memengaruhi apa pun selain channel-nya sendiri.
"""
import inspect

import numpy as np
import torch

from src.data.preprocess import layout_from_mask, preprocess_arrays
from src.models.router import GateCNN


def _phantom(seed=0, shape=(48, 52, 70)):
    rng = np.random.default_rng(seed)
    X, Y, Z = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    brain = (X / 0.8) ** 2 + (Y / 0.7) ** 2 + (Z / 0.9) ** 2 < 1
    return [np.where(brain, rng.uniform(50, 500, shape), 0).astype(np.float32) for _ in range(4)]


def test_slice_independent():
    assert list(inspect.signature(layout_from_mask).parameters) == ["mask"]
    vols = _phantom()
    ref = preprocess_arrays(vols, size=32)
    for i in range(4):
        changed = [v.copy() for v in vols]
        changed[i] = np.where(changed[i] != 0, changed[i] * 7 + 3, 0).astype(np.float32)
        out = preprocess_arrays(changed, size=32)
        assert np.array_equal(out["anchors"], ref["anchors"])
        assert out["z_c"] == ref["z_c"]
        assert np.array_equal(out["bbox"], ref["bbox"])
        for j in range(4):
            if j != i:
                assert np.array_equal(out["x"][j], ref["x"][j])


def test_zeroed_modality_does_not_leak_into_router():
    torch.manual_seed(0)
    router = GateCNN(p_gate=0.0).eval()
    R = router.n_anchors
    center = torch.randn(3, 4, R, 32, 32)
    for i in range(4):
        c = torch.ones(3, 4); c[:, i] = 0
        other = center.clone(); other[:, i] = torch.randn(3, R, 32, 32)
        assert torch.allclose(router(center, c), router(other, c))
