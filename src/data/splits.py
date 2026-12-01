"""§5 Data splitting: nested CV, stratified, seed 42, ditambah final model dan pemeriksaan train/val/test.

  outer    5-fold atas seluruh pasien. Outer fold o: test = fold o (pasien uji, ±99), dev = sisanya (±396).
           Setiap pasien tepat sekali menjadi pasien uji, jadi hasil akhir dinilai pada seluruh pasien.
  inner    5-fold di dalam dev tiap outer fold: dasar SELURUH pemilihan (jumlah epoch, TPE, gerbang
           spesialisasi, konfigurasi anti-collapse, nilai operasional aturan keputusan).
  full     final model: dev = seluruh pasien, inner 5-fold di seluruh pasien (prosedur pemilihan yang sama),
           tanpa pasien uji. Performanya diperkirakan oleh nested CV.
  holdout  pemeriksaan train/val/test (arahan pembimbing): satu split stratified train/val/test di awal.
  sep      test set terpisah (arahan pembimbing 1 Des 2026): test = test holdout (99), dev = train + val holdout
           (396), inner 5-fold di dev untuk pemilihan. Ditambahkan ke folds.json oleh add_sep() tanpa mengubah
           kunci lain.

Run di dalam outer fold o (atau 'full'):
  cv0..cv4  train = dev tanpa inner fold k, eval = inner fold k (out-of-fold). Tidak ada early stopping:
            eval hanya dipakai untuk kurva loss yang memilih jumlah epoch dan untuk prediksi out-of-fold.
  final     train = seluruh dev (refit, jumlah epoch tetap), eval = pasien uji outer fold o (kosong untuk 'full').

Pasien uji outer fold o tidak pernah masuk training, pemilihan epoch, maupun pemilihan apa pun di outer fold o.

Output: splits/folds.json
Jalankan:  python -m src.data.splits
"""
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src import paths
from src.common import load_json, now, save_json
from src.config import CFG, CV_RUNS, FINAL_RUN, FULL, N_INNER, N_OUTER, SEP

SEED = CFG["seeds"]["split"]
HCFG = CFG["holdout_check"]


def _inner(dev: np.ndarray, y_dev: np.ndarray, n_inner: int, seed: int) -> list:
    return [{"fold": k, "train": sorted(dev[a].tolist()), "eval": sorted(dev[b].tolist())}
            for k, (a, b) in enumerate(StratifiedKFold(n_inner, shuffle=True, random_state=seed).split(dev, y_dev))]


def make_splits(pids, y, n_outer=N_OUTER, n_inner=N_INNER, seed=SEED) -> dict:
    pids, y = np.asarray(pids), np.asarray(y)
    outer = []
    for o, (dev_i, test_i) in enumerate(StratifiedKFold(n_outer, shuffle=True, random_state=seed).split(pids, y)):
        dev = pids[dev_i]
        outer.append({"fold": o, "dev": sorted(dev.tolist()), "test": sorted(pids[test_i].tolist()),
                      "inner": _inner(dev, y[dev_i], n_inner, seed + o)})
    full = {"fold": FULL, "dev": sorted(pids.tolist()), "test": [], "inner": _inner(pids, y, n_inner, seed + n_outer)}
    return {"design": "nested_cv", "n_outer": n_outer, "n_inner": n_inner, "outer": outer, "full": full,
            "holdout": make_holdout(pids, y, seed)}


def make_holdout(pids, y, seed=SEED, test_size=HCFG["test_size"], val_size=HCFG["val_size"]) -> dict:
    """Satu split stratified train/val/test untuk pemeriksaan pendukung."""
    rest, test, y_rest, _ = train_test_split(pids, y, test_size=test_size, stratify=y, random_state=seed)
    train, val = train_test_split(rest, test_size=val_size, stratify=y_rest, random_state=seed)
    return {"train": sorted(train.tolist()), "val": sorted(val.tolist()), "test": sorted(test.tolist()),
            "seed": seed, "test_size": test_size, "val_size": val_size}


def make_sep(holdout: dict, ylut: dict, n_inner=N_INNER, seed=SEED) -> dict:
    """Test set terpisah: dev = train + val holdout, test = test holdout, inner 5-fold stratified di dev."""
    dev = np.array(sorted(holdout["train"] + holdout["val"]))
    y_dev = np.array([ylut[p] for p in dev])
    return {"fold": SEP, "dev": dev.tolist(), "test": sorted(holdout["test"]),
            "train": sorted(holdout["train"]), "val": sorted(holdout["val"]),
            "inner": _inner(dev, y_dev, n_inner, seed + N_OUTER + 1)}


def check_sep(s: dict, all_pids) -> None:
    f, h = s["sep"], s["holdout"]
    dev, test = set(f["dev"]), set(f["test"])
    assert not dev & test and dev | test == set(all_pids), "sep: dev/test salah"
    assert test == set(h["test"]), "sep: test harus sama dengan test holdout"
    assert set(f["train"]) | set(f["val"]) == dev and not set(f["train"]) & set(f["val"]), "sep: train/val salah"
    _check_inner(f, "sep")


def add_sep() -> dict:
    """Tambahkan kunci 'sep' ke splits/folds.json (sekali). Kunci lain tidak diubah; salinan cadangan dibuat."""
    import shutil
    s = load_splits()
    require_final_splits(s)
    manifest = pd.read_csv(paths.manifest_csv())
    manifest = manifest[manifest["complete"] == 1]
    ylut = dict(zip(manifest["pid"], manifest["y"]))
    sep = make_sep(s["holdout"], ylut)
    if "sep" in s:
        assert s["sep"] == sep, "kunci 'sep' di folds.json berbeda dari pembuatan ulang; dihentikan"
        return s
    backup = paths.splits_json().with_name("folds_sebelum_sep.json")
    if not backup.exists():
        shutil.copy(paths.splits_json(), backup)
    s["sep"] = sep
    check_sep(s, manifest["pid"])
    save_json(s, paths.splits_json())

    def desc(ps):
        return f"{len(ps)} (kelas 0: {sum(ylut[p] == 0 for p in ps)})"

    print(f"sep: dev {desc(sep['dev'])} | test {desc(sep['test'])} | train {desc(sep['train'])} | val {desc(sep['val'])}")
    print("   inner eval: " + ", ".join(desc(g["eval"]) for g in sep["inner"]))
    return s


def _check_inner(f: dict, name: str) -> None:
    dev = set(f["dev"])
    evals = []
    for g in f["inner"]:
        tr, ev = set(g["train"]), set(g["eval"])
        assert not tr & ev and tr | ev == dev, f"{name} inner {g['fold']}: train/eval salah"
        evals += g["eval"]
    assert sorted(evals) == sorted(dev), f"{name}: pasien dev tidak tepat sekali out-of-fold"


def check_splits(s: dict, all_pids) -> None:
    """Pemeriksaan wajib: pasien uji outer saling lepas dan mencakup seluruh pasien; dev = sisanya; inner fold
    mempartisi dev; train inner = dev tanpa fold eval-nya. Final model: dev = seluruh pasien, tanpa pasien uji.
    Holdout: train/val/test saling lepas dan mencakup seluruh pasien."""
    all_pids = set(all_pids)
    tests = [set(f["test"]) for f in s["outer"]]
    assert sum(len(t) for t in tests) == len(set().union(*tests)), "pasien uji outer fold beririsan"
    assert set().union(*tests) == all_pids, "pasien uji outer fold tidak mencakup seluruh pasien"
    for f in s["outer"]:
        dev, test = set(f["dev"]), set(f["test"])
        assert not dev & test and dev | test == all_pids, f"outer {f['fold']}: dev/test salah"
        _check_inner(f, f"outer {f['fold']}")
    if "full" in s:
        assert set(s["full"]["dev"]) == all_pids and not s["full"]["test"], "final model: dev harus seluruh pasien"
        _check_inner(s["full"], "full")
    if "holdout" in s:
        h = s["holdout"]
        parts = [set(h[k]) for k in ("train", "val", "test")]
        assert sum(map(len, parts)) == len(all_pids) and set().union(*parts) == all_pids, "holdout: train/val/test salah"


def load_splits() -> dict:
    s = load_json(paths.splits_json())
    if s.get("design") != "nested_cv":
        raise SystemExit("splits/folds.json masih rancangan lama (holdout). Jalankan: python -m src.data.splits")
    return s


def require_final_splits(s: dict) -> None:
    if "full" not in s or "holdout" not in s:
        raise SystemExit("splits/folds.json belum memuat final model dan holdout. Jalankan: python -m src.data.splits "
                         "(outer fold lama dipertahankan; pembuatan ulang dihentikan bila berbeda).")


def get_run(splits: dict, outer, run: str) -> dict:
    if outer == FULL:
        require_final_splits(splits)
        f = splits["full"]
    elif outer == SEP:
        if "sep" not in splits:
            raise SystemExit("splits/folds.json belum memuat kunci 'sep'. Jalankan: "
                             "python -m src.eval.separate_test --backbone dinov2_vitb14 --steps split")
        f = splits["sep"]
    else:
        f = splits["outer"][int(outer)]
    if run == FINAL_RUN:
        return {"name": run, "outer": outer, "train": f["dev"], "eval": f["test"]}
    g = f["inner"][CV_RUNS.index(run)]
    return {"name": run, "outer": outer, "train": g["train"], "eval": g["eval"]}


def eval_set(run: str) -> str:
    return "test" if run == FINAL_RUN else "inner"


def main():
    manifest = pd.read_csv(paths.manifest_csv())
    manifest = manifest[manifest["complete"] == 1].sort_values("pid").reset_index(drop=True)
    s = make_splits(manifest["pid"], manifest["y"])
    check_splits(s, manifest["pid"])
    if paths.splits_json().exists():
        old = load_json(paths.splits_json())
        if old.get("design") == "nested_cv" and old["outer"] != s["outer"]:
            raise SystemExit("Outer fold hasil pembuatan ulang berbeda dari splits/folds.json yang ada; dihentikan "
                             "supaya hasil nested CV yang sudah ada tetap berlaku.")
    ylut = dict(zip(manifest["pid"], manifest["y"]))
    save_json({"created": now(), "seed": SEED, "n": len(manifest), **s}, paths.splits_json())

    def desc(ps):
        return f"{len(ps)} (kelas 0: {sum(ylut[p] == 0 for p in ps)})"

    for f in s["outer"]:
        print(f"outer {f['fold']}: dev {desc(f['dev'])} | uji {desc(f['test'])}")
        print("   inner eval: " + ", ".join(desc(g["eval"]) for g in f["inner"]))
    print(f"final model: seluruh pasien {desc(s['full']['dev'])}")
    print("   inner eval: " + ", ".join(desc(g["eval"]) for g in s["full"]["inner"]))
    h = s["holdout"]
    print(f"holdout: train {desc(h['train'])} | val {desc(h['val'])} | test {desc(h['test'])}")
    print(f"tersimpan: {paths.splits_json()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
