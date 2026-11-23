"""EDA sebelum keputusan teknis (notebook 01b): satu kali baca seluruh NIfTI, statistik per pasien.

Yang dibaca per pasien: keempat modalitas versi `_bias` (yang dipakai) dan versi mentah (pembanding), serta
segmentasi tumor penyedia. Label kelas (derajat) TIDAK dipakai di sini; segmentasi tumor hanya untuk memeriksa
cakupan jendela slice dan ukuran tumor, tidak pernah menjadi input model.

Keluaran (outputs/eda/):
  patients.csv        satu baris per pasien: geometri, keselarasan antarmodalitas, rentang otak, bbox, ukuran tumor
  intensity.csv       satu baris per pasien × modalitas × versi (bias / mentah): statistik intensitas di brain mask
  slice_profiles.npz  per pasien: luas otak dan jumlah voxel lesi / core / enhancing per slice aksial
Fungsi murni `anchors_from_area` dan `coverage_table` dipakai notebook untuk membandingkan konfigurasi slice.

Jalankan:  python -m src.data.eda [--workers 6] [--overwrite]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import pandas as pd

from src import paths
from src.config import CFG, MODALITIES
from src.data.preprocess import brain_mask, layout_from_mask, square_bbox, tumor_path, used_slices

PCFG = CFG["preprocess"]
REGIONS = ("lesi", "core", "enhancing")
N_Z = 155                                  # jumlah slice aksial (diperiksa: seluruh volume 240 × 240 × 155)
PATCH = 14                                 # ukuran patch DINOv2 ViT-B/14


def eda_dir():
    return paths.outputs() / "eda"


def region_masks(seg: np.ndarray) -> dict:
    """Label BraTS: lesi = label > 0 (termasuk edema), core = 1 + 4, enhancing = 4."""
    return {"lesi": seg > 0, "core": (seg == 1) | (seg == 4), "enhancing": seg == 4}


# ---------------------------------------------------------------------------------------------
# Fungsi murni (tanpa I/O)
# ---------------------------------------------------------------------------------------------
def anchors_from_area(area: np.ndarray, n: int, step: int, shift: int = 0):
    """Sama dengan preprocess.select_slices, tetapi dari luas otak per slice; `shift` menggeser pusat jendela."""
    z_c = int(area.argmax())
    nz = np.nonzero(area)[0]
    half = n // 2
    anchors = np.clip(z_c + shift + step * np.arange(-half, n - half), nz[0] + 1, nz[-1] - 1)
    return z_c, anchors.astype(np.int64)


def coverage_one(per_slice: np.ndarray, anchors: np.ndarray) -> dict:
    trip = np.unique(np.concatenate([anchors - 1, anchors, anchors + 1]))
    total = per_slice.sum()
    return {"frac_seen": float(per_slice[trip].sum() / total), "none_seen": bool(per_slice[trip].sum() == 0),
            "max_slice_seen": bool(int(per_slice.argmax()) in set(trip.tolist()))}


def coverage_table(prof: dict, configs, shifts=(0,)) -> pd.DataFrame:
    """Satu baris per pasien × konfigurasi (n, step) × pergeseran × wilayah tumor."""
    rows = []
    for i, pid in enumerate(prof["pid"]):
        area = prof["brain_area"][i]
        for n, step in configs:
            for s in shifts:
                _, anchors = anchors_from_area(area, n, step, s)
                for r in REGIONS:
                    per = prof[r][i]
                    if per.sum() == 0:
                        continue
                    rows.append({"pid": pid, "n_anchors": n, "step": step, "shift": s, "region": r,
                                 "window_slices": int(len(np.unique(np.concatenate([anchors - 1, anchors,
                                                                                   anchors + 1])))),
                                 **coverage_one(per, anchors)})
    return pd.DataFrame(rows)


def equivalent_diameter(area_px: float) -> float:
    return float(2 * np.sqrt(area_px / np.pi))


# ---------------------------------------------------------------------------------------------
# I/O per pasien
# ---------------------------------------------------------------------------------------------
def _load(path):
    img = nib.load(path)
    can = nib.as_closest_canonical(img)
    return img, can, can.get_fdata(dtype=np.float32)


def _intensity(vol: np.ndarray, mask: np.ndarray, area: np.ndarray) -> dict:
    inside = vol[mask]
    p1, p50, p99 = np.percentile(inside, [1, 50, 99])
    # Ketidakseragaman lambat sepanjang sumbu aksial: CV median per slice, hanya slice yang otaknya luas
    big = np.nonzero(area >= 0.5 * area.max())[0]
    med = np.array([np.median(vol[:, :, z][mask[:, :, z]]) for z in big])
    return {"p1": float(p1), "p50": float(p50), "p99": float(p99), "max": float(inside.max()),
            "mean": float(inside.mean()), "std": float(inside.std()),
            "frac_nonpositive": float((inside <= 0).mean()),
            "slice_median_cv": float(med.std() / (abs(med.mean()) + 1e-8))}


def patient_stats(job):
    pid, bias_paths, raw_paths = job
    try:
        loaded = [_load(p) for p in bias_paths]
        vols = [v for _, _, v in loaded]
        ref = loaded[0][1]
        mask = brain_mask(vols)
        area = mask.sum(axis=(0, 1)).astype(np.int64)
        z_c, anchors, (r0, c0, side) = layout_from_mask(mask)
        nz = np.nonzero(area)[0]

        seg_img, seg_can, seg = _load(tumor_path(bias_paths[0]))
        same_affine = all(np.allclose(c.affine, ref.affine, atol=1e-3) for _, c, _ in loaded[1:] + [(0, seg_can, 0)])
        same_shape = all(v.shape == vols[0].shape for v in vols + [seg])

        row = {"pid": pid, "error": "",
               "axcodes": "".join(nib.aff2axcodes(loaded[0][0].affine)),
               "shape": "x".join(map(str, vols[0].shape)),
               "spacing": "x".join(f"{z:.3f}" for z in ref.header.get_zooms()[:3]),
               "same_affine_all": bool(same_affine), "same_shape_all": bool(same_shape),
               "seg_labels": "-".join(str(int(v)) for v in np.unique(seg)),
               "brain_voxels": int(mask.sum()), "z_lo": int(nz[0]), "z_hi": int(nz[-1]),
               "brain_slices": int(nz[-1] - nz[0] + 1), "z_c": int(z_c), "bbox_side": int(side),
               "scale_224": float(PCFG["image_size"] / side)}
        used = used_slices(z_c, anchors)
        rb0, cb0, sideb = square_bbox(mask, used, 0.0)
        row["brain_bbox_side_nomargin"] = int(sideb)

        regions = region_masks(seg)
        per_slice = {}
        for r, m in regions.items():
            per = m.sum(axis=(0, 1)).astype(np.int64)
            per_slice[r] = per
            row[f"{r}_voxels"] = int(per.sum())
            if per.sum() == 0:
                continue
            z = np.arange(len(per))
            tz = np.nonzero(per)[0]
            row[f"{r}_z_min"], row[f"{r}_z_max"] = int(tz[0]), int(tz[-1])
            row[f"{r}_z_centroid"] = float((z * per).sum() / per.sum())        # pusat massa voxel
            row[f"{r}_z_maxslice"] = int(per.argmax())
            d_mm = equivalent_diameter(per.max())                              # spacing 1 mm
            row[f"{r}_diam_mm"] = d_mm
            row[f"{r}_diam_px224"] = d_mm * row["scale_224"]
            row[f"{r}_diam_patches"] = d_mm * row["scale_224"] / PATCH
            # bagian tumor di slice terpakai yang jatuh di dalam bbox crop
            sub = m[:, :, used]
            box = sub[max(r0, 0): r0 + side, max(c0, 0): c0 + side].sum()
            row[f"{r}_frac_in_bbox"] = float(box / sub.sum()) if sub.sum() > 0 else float("nan")  # nan: di luar jendela

        inten = []
        for mod, (_, _, v), rp in zip(MODALITIES, loaded, raw_paths):
            inten.append({"pid": pid, "modality": mod, "version": "bias", **_intensity(v, mask, area)})
            if rp.exists():
                _, _, raw = _load(rp)
                inten.append({"pid": pid, "modality": mod, "version": "mentah", **_intensity(raw, mask, area)})
        return row, inten, {"brain_area": area, **per_slice}
    except Exception as e:  # noqa: BLE001
        return {"pid": pid, "error": repr(e)}, [], None


def run(workers: int = 6, overwrite: bool = False) -> None:
    out = eda_dir()
    if not overwrite and all((out / f).exists() for f in ("patients.csv", "intensity.csv", "slice_profiles.npz")):
        print(f"sudah ada: {out} (pakai --overwrite untuk menghitung ulang)")
        return
    m = pd.read_csv(paths.manifest_csv())
    m = m[m["complete"] == 1].sort_values("pid")
    suffix = CFG["file_suffix"]
    jobs = []
    for _, r in m.iterrows():
        bias = [paths.ROOT / r[f"path_{mod}"] for mod in MODALITIES]
        raw = [p.with_name(p.name.replace(f"{suffix}.nii.gz", ".nii.gz")) for p in bias]
        jobs.append((r["pid"], bias, raw))

    rows, inten, prof = [], [], {k: [] for k in ("pid", "brain_area", *REGIONS)}
    with ProcessPoolExecutor(workers) as ex:
        for i, (row, it, pr) in enumerate(ex.map(patient_stats, jobs, chunksize=2), 1):
            rows.append(row)
            inten += it
            if pr is not None:
                prof["pid"].append(row["pid"])
                for k, v in pr.items():
                    prof[k].append(v)
            if row["error"]:
                print(f"[{i}/{len(jobs)}] {row['pid']} ERROR {row['error']}")
            elif i % 50 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}]", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "patients.csv", index=False)
    pd.DataFrame(inten).to_csv(out / "intensity.csv", index=False)
    np.savez_compressed(out / "slice_profiles.npz", pid=np.array(prof["pid"]),
                        **{k: np.stack(prof[k]) for k in ("brain_area", *REGIONS)})
    print(f"tersimpan: {out} ({sum(r['error'] == '' for r in rows)} pasien, "
          f"{sum(r['error'] != '' for r in rows)} error)")


def load_profiles() -> dict:
    d = np.load(eda_dir() / "slice_profiles.npz")
    return {k: d[k] for k in d.files}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    run(args.workers, args.overwrite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
