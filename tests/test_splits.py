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


def test_final_model_split():
    """Final model: dev = seluruh pasien, tanpa pasien uji; inner fold mempartisi seluruh pasien."""
    from src.config import CV_RUNS, FULL
    pids, y = _synthetic()
    s = make_splits(pids, y)
    assert sorted(s["full"]["dev"]) == sorted(pids) and s["full"]["test"] == []
    final = get_run(s, FULL, FINAL_RUN)
    assert sorted(final["train"]) == sorted(pids) and final["eval"] == []
    oof = [p for run in CV_RUNS for p in get_run(s, FULL, run)["eval"]]
    assert sorted(oof) == sorted(pids)


def test_holdout_split():
    """Train/val/test saling lepas, mencakup seluruh pasien, stratified, kira-kira 64/16/20."""
    pids, y = _synthetic()
    h = make_splits(pids, y)["holdout"]
    parts = [set(h[k]) for k in ("train", "val", "test")]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    assert set().union(*parts) == set(pids)
    assert (len(h["train"]), len(h["val"]), len(h["test"])) == (128, 32, 40)
    ylut = dict(zip(pids, y))
    assert sum(ylut[p] == 0 for p in h["test"]) == 8                  # stratified: 40 x 0,20


def test_outer_folds_unchanged_by_new_keys():
    """Menambah final model dan holdout tidak boleh mengubah outer fold nested CV yang sudah dipakai."""
    if not paths.splits_json().exists():
        pytest.skip("splits/folds.json belum dibuat")
    from src.common import load_json
    old = load_json(paths.splits_json())
    if old.get("design") != "nested_cv":
        pytest.skip("rancangan lama")
    m = pd.read_csv(paths.manifest_csv())
    m = m[m["complete"] == 1].sort_values("pid")
    assert make_splits(m["pid"], m["y"])["outer"] == old["outer"]
