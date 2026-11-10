import numpy as np
import pandas as pd
import pytest

from src import paths
from src.config import CFG
from src.data.audit import dice
from src.data.preprocess import brain_mask


def test_mask_identical():
    """§2.4 butir 7: Dice brain mask antarmodalitas >= 0.999 pada seluruh pasien lengkap."""
    path = paths.audit_dir() / "mask_dice.csv"
    if not path.exists():
        pytest.skip("audit belum dijalankan")
    df = pd.read_csv(path)
    assert (df["error"].fillna("") == "").all()
    known = CFG["audit"].get("mask_known_anomalies") or {}
    below = df.loc[df["dice_min"] < CFG["audit"]["mask_dice_min"], "pid"]
    assert set(below) <= set(known), f"Dice < ambang tanpa penjelasan: {sorted(set(below) - set(known))}"


def test_common_mask_and_dice():
    a = np.zeros((5, 5, 5)); a[1:4, 1:4, 1:4] = 1
    b = a.copy(); b[1, 1, 1] = 0
    assert dice(a != 0, a != 0) == 1.0
    assert dice(a != 0, b != 0) < 1.0
    assert brain_mask([a, b, a, a]).sum() == (b != 0).sum()
