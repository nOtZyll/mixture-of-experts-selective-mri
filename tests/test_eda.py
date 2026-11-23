"""EDA: jendela slice dari luas otak harus identik dengan pemilihan slice preprocessing."""
import numpy as np

from src.data.eda import anchors_from_area, coverage_one
from src.data.preprocess import select_slices


def test_anchors_match_preprocessing():
    rng = np.random.default_rng(0)
    for _ in range(20):
        mask = np.zeros((8, 8, 155), bool)
        lo, hi = sorted(rng.integers(5, 150, 2))
        mask[2:6, 2:6, lo:hi + 1] = rng.random((4, 4, hi - lo + 1)) > 0.3
        mask[:, :, (lo + hi) // 2] = True
        for n, step in [(16, 3), (24, 3), (32, 2)]:
            z_c, a = select_slices(mask, n, step)
            z2, a2 = anchors_from_area(mask.sum(axis=(0, 1)), n, step)
            assert z_c == z2 and np.array_equal(a, a2)


def test_coverage_one():
    per = np.zeros(155, int)
    per[50:60] = 1
    per[55] = 5
    c = coverage_one(per, np.array([52, 55]))
    assert c["max_slice_seen"] and not c["none_seen"]
    assert abs(c["frac_seen"] - (6 + 4) / 14) < 1e-9          # slice 51..56 terlihat
