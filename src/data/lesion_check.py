"""Cek cakupan tumor oleh anchor slice, untuk seluruh pasien (laporan saja; tumor mask tidak pernah jadi input).

Anchor dihitung persis seperti preprocessing (select_slices dari common brain mask). Slice yang dilihat expert
= gabungan triplet (k-1, k, k+1) dari setiap anchor; slice router = z_c.
Konfigurasi yang dipakai dibaca dari configs/base.yaml (sekarang 28 anchor, jarak 3). Konfigurasi proposal
awal (16 anchor, jarak 3) dan beberapa alternatif tetap dihitung sebagai pembanding. Temuan cek ini menjadi
dasar perubahan jumlah anchor bersama EDA notebook 01b (technical.md §3.1, §22 butir 46).
Kode cek ini sengaja dipertahankan.

Wilayah tumor (label segmentasi BraTS): lesi = label > 0 (termasuk edema), core = label 1 + 4,
enhancing = label 4.

Output: outputs/preprocess/tumor_slice_coverage.csv  (satu baris per pasien × konfigurasi × wilayah)
Jalankan:  python -m src.data.lesion_check [--workers 8]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import pandas as pd

from src import paths
from src.config import CFG, MODALITIES
from src.data.preprocess import select_slices

PCFG = CFG["preprocess"]
CURRENT = (PCFG["n_anchors"], PCFG["anchor_step"])
PROPOSAL = (16, 3)                      # konfigurasi proposal awal [P 3.3.1]
CONFIGS = [CURRENT] + [c for c in [PROPOSAL, (16, 2), (16, 4), (24, 3), (32, 2)] if c != CURRENT]
REGIONS = {"lesi": lambda s: s > 0, "core": lambda s: (s == 1) | (s == 4), "enhancing": lambda s: s == 4}


def config_label(n, step) -> str:
    tag = {CURRENT: " (dipakai)", PROPOSAL: " (proposal awal)"}.get((n, step), "")
    return f"{n} anchor × jarak {step}{tag}"


def _canon(path) -> np.ndarray:
    return np.asanyarray(nib.as_closest_canonical(nib.load(path)).dataobj)


def coverage(per_slice: np.ndarray, z_c: int, anchors: np.ndarray) -> dict:
    """per_slice: jumlah voxel tumor per slice aksial."""
    anchors = np.unique(anchors)
    trip = np.unique(np.concatenate([anchors - 1, anchors, anchors + 1]))
    total = per_slice.sum()
    tz = np.nonzero(per_slice)[0]
    n_trip = int(sum(per_slice[k - 1: k + 2].sum() > 0 for k in anchors))
    return {
        "n_unique_anchors": len(anchors),
        "n_triplets_with_tumor": n_trip,
        "frac_voxels_seen": float(per_slice[trip].sum() / total),
        "frac_tumor_slices_seen": float(np.isin(tz, trip).mean()),
        "max_slice_seen": bool(int(per_slice.argmax()) in set(trip.tolist())),
        "router_slice_has_tumor": bool(per_slice[z_c] > 0),
        "tumor_z_min": int(tz[0]), "tumor_z_max": int(tz[-1]),
        "anchor_z_min": int(anchors.min()), "anchor_z_max": int(anchors.max()), "z_c": int(z_c),
    }


def patient_rows(job):
    pid, mod_paths, seg_path = job
    try:
        mask = np.logical_and.reduce([_canon(p) != 0 for p in mod_paths])
        seg = _canon(seg_path)
    except Exception as e:  # noqa: BLE001
        return [{"pid": pid, "error": repr(e)}]
    rows = []
    for n, step in CONFIGS:
        z_c, anchors = select_slices(mask, n, step)
        for region, fn in REGIONS.items():
            per_slice = fn(seg).sum(axis=(0, 1))
            row = {"pid": pid, "config": config_label(n, step), "n_anchors": n, "step": step, "region": region,
                   "tumor_voxels": int(per_slice.sum()), "error": ""}
            if row["tumor_voxels"] > 0:
                row.update(coverage(per_slice, z_c, anchors))
            rows.append(row)
    return rows


def run(workers: int = 8) -> pd.DataFrame:
    m = pd.read_csv(paths.manifest_csv())
    m = m[m["complete"] == 1].sort_values("pid")
    jobs = []
    for _, r in m.iterrows():
        t1 = paths.ROOT / r["path_T1"]
        seg = t1.with_name(t1.name.replace(f"_T1{CFG['file_suffix']}.nii.gz", "_tumor_segmentation.nii.gz"))
        jobs.append((r["pid"], [paths.ROOT / r[f"path_{mod}"] for mod in MODALITIES], seg))
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for i, rs in enumerate(ex.map(patient_rows, jobs, chunksize=2), 1):
            rows += rs
            if i % 50 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}]")
    df = pd.DataFrame(rows)
    out = paths.preprocess_dir() / "tumor_slice_coverage.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def summary(df: pd.DataFrame) -> pd.DataFrame:
    d = df[(df["error"].fillna("") == "") & (df["tumor_voxels"] > 0)].copy()
    d["config"] = [config_label(int(n), int(s)) for n, s in zip(d["n_anchors"], d["step"])]   # label terkini
    order = [config_label(n, s) for n, s in CONFIGS]
    d["config"] = pd.Categorical(d["config"], [o for o in order if o in set(d["config"])])
    d["region"] = pd.Categorical(d["region"], list(REGIONS))
    g = d.groupby(["config", "region"], observed=True)
    return pd.DataFrame({
        "pasien": g["pid"].nunique(),
        "tanpa triplet bertumor": g["n_triplets_with_tumor"].apply(lambda s: int((s == 0).sum())),
        "triplet bertumor (median)": g["n_triplets_with_tumor"].median(),
        "triplet bertumor (min)": g["n_triplets_with_tumor"].min(),
        "voxel terlihat (median)": g["frac_voxels_seen"].median(),
        "voxel terlihat (min)": g["frac_voxels_seen"].min(),
        "slice tumor terbesar terlihat": g["max_slice_seen"].mean(),
        "slice router berisi tumor": g["router_slice_has_tumor"].mean(),
    })


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    df = run(args.workers)
    print(summary(df).round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
