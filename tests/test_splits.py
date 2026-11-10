import numpy as np
import pandas as pd
import pytest

from src import paths
from src.config import ALL_RUNS, FINAL_RUN, N_INNER, N_OUTER, OUTER_FOLDS
from src.data.splits import check_splits, get_run, load_splits, make_splits


def _synthetic():
    pids = [f"P{i:03d}" for i in range(200)]
    y = np.array([0] * 40 + [1] * 160)
    return pids, y


def test_splits_synthetic():
    pids, y = _synthetic()
    s = make_splits(pids, y)
    check_splits(s, pids)
    assert len(s["outer"]) == N_OUTER
    ylut = dict(zip(pids, y))
    for f in s["outer"]:
        assert len(f["inner"]) == N_INNER
        assert sum(ylut[p] == 0 for p in f["test"]) == 8                 # stratified: 40 / 5


def test_every_patient_tested_exactly_once():
    pids, y = _synthetic()
    s = make_splits(pids, y)
    tested = [p for o in OUTER_FOLDS for p in get_run(s, o, FINAL_RUN)["eval"]]
    assert sorted(tested) == sorted(pids)


def test_outer_test_isolated():
    """Pasien uji outer fold o tidak pernah masuk train maupun eval run inner mana pun di outer fold o."""
    pids, y = _synthetic()
    s = make_splits(pids, y)
    for o in OUTER_FOLDS:
        test = set(s["outer"][o]["test"])
        for run in ALL_RUNS:
            r = get_run(s, o, run)
            assert not set(r["train"]) & test, (o, run)
            assert not set(r["train"]) & set(r["eval"]), (o, run)
            if run == FINAL_RUN:
                assert set(r["eval"]) == test
            else:
                assert not set(r["eval"]) & test, (o, run)


def test_splits():
    """Berkas sungguhan."""
    if not paths.splits_json().exists() or not paths.manifest_csv().exists():
        pytest.skip("splits/folds.json belum dibuat")
    try:
        s = load_splits()
    except SystemExit:
        pytest.skip("splits/folds.json masih rancangan lama; jalankan ulang src.data.splits")
    m = pd.read_csv(paths.manifest_csv())
    check_splits(s, m.loc[m["complete"] == 1, "pid"])
