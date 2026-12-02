"""Test set terpisah (arahan pembimbing 1 Des 2026): split 'sep' dan aturan early stopping."""
import numpy as np
import pytest

from src.config import ALL_RUNS, FINAL_RUN, N_INNER, SEP, outer_offset, parse_outer
from src.data.splits import check_sep, get_run, make_sep, make_splits
from src.paths import inner_set, outer_name
from src.train.epochs import early_stopping_epoch


def _synthetic():
    pids = [f"P{i:03d}" for i in range(200)]
    y = np.array([0] * 40 + [1] * 160)
    return pids, y


def _with_sep():
    pids, y = _synthetic()
    s = make_splits(pids, y)
    s["sep"] = make_sep(s["holdout"], dict(zip(pids, y)))
    return s, pids


def test_sep_split_valid_and_test_isolated():
    s, pids = _with_sep()
    check_sep(s, pids)
    test = set(s["sep"]["test"])
    assert test == set(s["holdout"]["test"])
    assert len(s["sep"]["inner"]) == N_INNER
    for run in ALL_RUNS:
        r = get_run(s, SEP, run)
        assert not set(r["train"]) & test, f"{run}: pasien test masuk train"
        if run != FINAL_RUN:
            assert not set(r["eval"]) & test, f"{run}: pasien test masuk inner fold"
    assert set(get_run(s, SEP, FINAL_RUN)["eval"]) == test


def test_sep_key_plumbing():
    assert parse_outer("sep") == SEP and outer_name(SEP) == "sep" and inner_set(SEP) == "sep_inner"
    assert outer_offset(SEP) not in (outer_offset(0), outer_offset("full"))


def test_early_stopping_uses_past_epochs_only():
    c = np.array([5, 4, 3, 2, 3, 4, 5, 6, 0.1, 0.1, 0.1], dtype=float)
    es = early_stopping_epoch(c, patience=3, window=1)
    assert es["epochs"] == 4 and es["stopped_at"] == 7          # titik 0,1 sesudah berhenti tidak terlihat
    assert early_stopping_epoch(c, patience=10, window=1)["epochs"] == 9


def test_early_stopping_window_and_min_index():
    c = np.array([5, 4, 1, 4, 4, 3, 3, 3, 3, 3, 3, 3], dtype=float)  # lonjakan turun tunggal di indeks 2
    assert early_stopping_epoch(c, patience=20, window=1)["index"] == 2
    assert early_stopping_epoch(c, patience=20, window=3)["index"] != 2
    assert early_stopping_epoch(c, patience=20, window=1, min_index=4)["index"] >= 4
    with pytest.raises(ValueError):
        early_stopping_epoch(c, min_index=len(c))


def test_cost_sep_paths():
    from src.cost.common import cost_csv, resolve
    assert resolve("sep") == (SEP, SEP)
    assert resolve("sep", "sep") == (SEP, SEP)
    assert resolve(0) == (0, 0)
    p = cost_csv("dinov2_vitb14", "latency", SEP)
    assert p.parent.name == "sep_refit" and p.name == "cost_latency.csv"
