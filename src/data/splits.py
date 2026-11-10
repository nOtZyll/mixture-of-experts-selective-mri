"""§5 Data splitting: nested CV, stratified, seed 42.

  outer  5-fold atas seluruh pasien. Outer fold o: test = fold o (pasien uji, ±99), dev = sisanya (±396).
         Setiap pasien tepat sekali menjadi pasien uji, jadi hasil akhir dinilai pada seluruh pasien.
  inner  5-fold di dalam dev tiap outer fold: dasar SELURUH pemilihan (jumlah epoch, TPE, gerbang
         spesialisasi, konfigurasi anti-collapse, nilai operasional aturan keputusan).

Run di dalam outer fold o:
  cv0..cv4  train = dev tanpa inner fold k, eval = inner fold k (out-of-fold). Tidak ada early stopping:
            eval hanya dipakai untuk kurva loss yang memilih jumlah epoch dan untuk prediksi out-of-fold.
  final     train = seluruh dev (refit, jumlah epoch tetap), eval = pasien uji outer fold o.

Pasien uji outer fold o tidak pernah masuk training, pemilihan epoch, maupun pemilihan apa pun di outer fold o.

Output: splits/folds.json
Jalankan:  python -m src.data.splits
"""
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src import paths
from src.common import load_json, now, save_json
from src.config import CFG, CV_RUNS, FINAL_RUN, N_INNER, N_OUTER

SEED = CFG["seeds"]["split"]


def make_splits(pids, y, n_outer=N_OUTER, n_inner=N_INNER, seed=SEED) -> dict:
    pids, y = np.asarray(pids), np.asarray(y)
    outer = []
    for o, (dev_i, test_i) in enumerate(StratifiedKFold(n_outer, shuffle=True, random_state=seed).split(pids, y)):
        dev, y_dev = pids[dev_i], y[dev_i]
        inner = [{"fold": k, "train": sorted(dev[a].tolist()), "eval": sorted(dev[b].tolist())}
                 for k, (a, b) in enumerate(StratifiedKFold(n_inner, shuffle=True, random_state=seed + o)
                                            .split(dev, y_dev))]
        outer.append({"fold": o, "dev": sorted(dev.tolist()), "test": sorted(pids[test_i].tolist()), "inner": inner})
    return {"design": "nested_cv", "n_outer": n_outer, "n_inner": n_inner, "outer": outer}


def check_splits(s: dict, all_pids) -> None:
    """Pemeriksaan wajib: pasien uji outer saling lepas dan mencakup seluruh pasien; dev = sisanya; inner fold
    mempartisi dev; train inner = dev tanpa fold eval-nya."""
    all_pids = set(all_pids)
    tests = [set(f["test"]) for f in s["outer"]]
    assert sum(len(t) for t in tests) == len(set().union(*tests)), "pasien uji outer fold beririsan"
    assert set().union(*tests) == all_pids, "pasien uji outer fold tidak mencakup seluruh pasien"
    for f in s["outer"]:
        dev, test = set(f["dev"]), set(f["test"])
        assert not dev & test and dev | test == all_pids, f"outer {f['fold']}: dev/test salah"
        evals = []
        for g in f["inner"]:
            tr, ev = set(g["train"]), set(g["eval"])
            assert not tr & ev and tr | ev == dev, f"outer {f['fold']} inner {g['fold']}: train/eval salah"
            evals += g["eval"]
        assert sorted(evals) == sorted(dev), f"outer {f['fold']}: pasien dev tidak tepat sekali out-of-fold"


def load_splits() -> dict:
    s = load_json(paths.splits_json())
    if s.get("design") != "nested_cv":
        raise SystemExit("splits/folds.json masih rancangan lama (holdout). Jalankan: python -m src.data.splits")
    return s


def get_run(splits: dict, outer: int, run: str) -> dict:
    f = splits["outer"][int(outer)]
    if run == FINAL_RUN:
        return {"name": run, "outer": int(outer), "train": f["dev"], "eval": f["test"]}
    g = f["inner"][CV_RUNS.index(run)]
    return {"name": run, "outer": int(outer), "train": g["train"], "eval": g["eval"]}


def eval_set(run: str) -> str:
    return "test" if run == FINAL_RUN else "inner"


def main():
    manifest = pd.read_csv(paths.manifest_csv())
    manifest = manifest[manifest["complete"] == 1].sort_values("pid").reset_index(drop=True)
    s = make_splits(manifest["pid"], manifest["y"])
    check_splits(s, manifest["pid"])
    ylut = dict(zip(manifest["pid"], manifest["y"]))
    save_json({"created": now(), "seed": SEED, "n": len(manifest), **s}, paths.splits_json())

    def desc(ps):
        return f"{len(ps)} (kelas 0: {sum(ylut[p] == 0 for p in ps)})"

    for f in s["outer"]:
        print(f"outer {f['fold']}: dev {desc(f['dev'])} | uji {desc(f['test'])}")
        print("   inner eval: " + ", ".join(desc(g["eval"]) for g in f["inner"]))
    print(f"tersimpan: {paths.splits_json()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
