"""§3 Preprocessing: RAS+, normalisasi per pasien di dalam brain mask, 28 anchor 2.5D, crop + resize 224.

Output per pasien lengkap, float16:
  cache/img/{pid}.npz
    x        (4, 28, 3, 224, 224)   modalitas × anchor × channel × H × W
    center   (4, 224, 224)          input router (slice pusat z_c)
    anchors  (28,)                  indeks slice aksial anchor
    z_c, bbox (r0, c0, side)
Laporan:
  outputs/preprocess/lesion_coverage.csv   cakupan lesi oleh anchor (segmentasi tumor HANYA untuk laporan)
  outputs/preprocess/visual/{pid}.png      visual check >= 10 pasien

Jalankan:  python -m src.data.preprocess [--workers 6] [--overwrite]
"""
import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src import paths
from src.config import CFG, MODALITIES

PCFG = CFG["preprocess"]


# ---------------------------------------------------------------------------------------------
# Fungsi murni (tanpa I/O), dipakai juga oleh tes
# ---------------------------------------------------------------------------------------------
def brain_mask(vols) -> np.ndarray:
    """Common brain mask: voxel bukan nol di keempat modalitas."""
    return np.logical_and.reduce([v != 0 for v in vols])


def normalize(vol: np.ndarray, mask: np.ndarray, pcts=(1, 99)) -> np.ndarray:
    """Pers. 2.1-2.2: clip persentil di dalam mask, Z-Score di dalam mask, luar mask = 0."""
    lo, hi = np.percentile(vol[mask], pcts)
    vol = np.clip(vol, lo, hi)
    inside = vol[mask]
    vol = (vol - inside.mean()) / (inside.std() + 1e-8)
    vol[~mask] = 0
    return vol.astype(np.float32)


def select_slices(mask: np.ndarray, n_anchors: int = PCFG["n_anchors"], step: int = PCFG["anchor_step"]):
    """Slice pusat dan anchor, HANYA dari brain mask (tidak dari modalitas tertentu)."""
    area = mask.sum(axis=(0, 1))
    z_c = int(area.argmax())
    nz = np.nonzero(area)[0]
    z_lo, z_hi = int(nz[0]), int(nz[-1])
    half = n_anchors // 2
    offsets = step * np.arange(-half, n_anchors - half)
    anchors = np.clip(z_c + offsets, z_lo + 1, z_hi - 1).astype(np.int64)
    return z_c, anchors


def used_slices(z_c: int, anchors: np.ndarray) -> np.ndarray:
    return np.unique(np.concatenate([anchors - 1, anchors, anchors + 1, [z_c]]))


def square_bbox(mask: np.ndarray, slices: np.ndarray, margin: float = 0.05):
    """Bounding box in-plane gabungan mask pada slice terpakai, +margin tiap sisi, lalu bujur sangkar."""
    m2d = mask[:, :, slices].any(axis=2)
    rows = np.nonzero(m2d.any(axis=1))[0]
    cols = np.nonzero(m2d.any(axis=0))[0]
    r0, r1 = rows[0], rows[-1] + 1
    c0, c1 = cols[0], cols[-1] + 1
    h, w = r1 - r0, c1 - c0
    r0, r1 = r0 - margin * h, r1 + margin * h
    c0, c1 = c0 - margin * w, c1 + margin * w
    side = int(math.ceil(max(r1 - r0, c1 - c0)))
    rc, cc = (r0 + r1) / 2, (c0 + c1) / 2
    return int(math.floor(rc - side / 2)), int(math.floor(cc - side / 2)), side


def crop_pad(arr: np.ndarray, r0: int, c0: int, side: int) -> np.ndarray:
    """Crop dua sumbu pertama ke kotak (r0, c0, side); bagian di luar volume diisi 0."""
    out = np.zeros((side, side) + arr.shape[2:], dtype=arr.dtype)
    R, C = arr.shape[:2]
    sr0, sr1 = max(r0, 0), min(r0 + side, R)
    sc0, sc1 = max(c0, 0), min(c0 + side, C)
    if sr1 > sr0 and sc1 > sc0:
        out[sr0 - r0: sr1 - r0, sc0 - c0: sc1 - c0] = arr[sr0:sr1, sc0:sc1]
    return out


def resize_stack(stack: np.ndarray, size: int) -> np.ndarray:
    """(C, H, W) -> (C, size, size), bilinear dengan antialias."""
    t = torch.from_numpy(np.ascontiguousarray(stack)).float().unsqueeze(0)
    t = F.interpolate(t, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return t.squeeze(0).numpy()


def layout_from_mask(mask: np.ndarray):
    """Indeks slice dan bbox; fungsi dari mask saja."""
    z_c, anchors = select_slices(mask, PCFG["n_anchors"], PCFG["anchor_step"])
    bbox = square_bbox(mask, used_slices(z_c, anchors), PCFG["bbox_margin"])
    return z_c, anchors, bbox


def preprocess_arrays(vols, size: int = PCFG["image_size"]) -> dict:
    """vols: daftar 4 volume RAS+ (X, Y, Z) urutan MODALITIES."""
    mask = brain_mask(vols)
    vols = [normalize(v, mask, PCFG["clip_percentiles"]) for v in vols]
    z_c, anchors, (r0, c0, side) = layout_from_mask(mask)

    planes = []                                   # urutan: modalitas, anchor, channel (k-1, k, k+1)
    for v in vols:
        for k in anchors:
            planes += [v[:, :, k - 1], v[:, :, k], v[:, :, k + 1]]
    planes += [v[:, :, z_c] for v in vols]        # 4 slice pusat untuk router
    stack = np.stack(planes, axis=-1)             # (X, Y, C)
    stack = crop_pad(stack, r0, c0, side).transpose(2, 0, 1)
    stack = resize_stack(stack, size)

    n_a = len(anchors)
    x = stack[: 4 * n_a * 3].reshape(4, n_a, 3, size, size)
    center = stack[4 * n_a * 3:]
    return {"x": x.astype(np.float16), "center": center.astype(np.float16),
            "anchors": anchors, "z_c": z_c, "bbox": np.array([r0, c0, side]), "mask": mask}


# ---------------------------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------------------------
def load_ras(path) -> np.ndarray:
    img = nib.as_closest_canonical(nib.load(path))
    return img.get_fdata(dtype=np.float32)           # sumbu ke-3 = aksial


def tumor_path(t1_path):
    """{sid}_T1_bias.nii.gz -> {sid}_tumor_segmentation.nii.gz (hanya untuk laporan cakupan)."""
    name = t1_path.name.replace(f"_T1{CFG['file_suffix']}.nii.gz", "_tumor_segmentation.nii.gz")
    return t1_path.with_name(name)


def lesion_coverage(tumor: np.ndarray, z_c, anchors, bbox) -> dict:
    total = int(tumor.sum())
    if total == 0:
        return {"tumor_voxels": 0}
    covered = used_slices(z_c, anchors)
    per_slice = tumor.sum(axis=(0, 1))
    r0, c0, side = bbox
    in_box = crop_pad(tumor[:, :, covered], r0, c0, side).sum()
    tz = np.nonzero(per_slice)[0]
    return {
        "tumor_voxels": total,
        "frac_voxels_in_used_slices": float(per_slice[covered].sum() / total),
        "frac_tumor_slices_covered": float(np.isin(tz, covered).mean()),
        "max_tumor_slice_covered": bool(int(per_slice.argmax()) in set(covered.tolist())),
        "frac_used_voxels_in_bbox": float(in_box / max(per_slice[covered].sum(), 1)),
        "tumor_z_range": f"{tz[0]}-{tz[-1]}", "anchor_z_range": f"{anchors.min()}-{anchors.max()}",
    }


def process_patient(job):
    pid, mod_paths, overwrite = job
    out = paths.img_file(pid)
    try:
        vols = [load_ras(p) for p in mod_paths]
        res = preprocess_arrays(vols)
        if overwrite or not out.exists():
            np.savez_compressed(out, x=res["x"], center=res["center"], anchors=res["anchors"],
                                z_c=res["z_c"], bbox=res["bbox"])
        row = {"pid": pid, "z_c": res["z_c"], "bbox_side": int(res["bbox"][2]), "error": ""}
        tp = tumor_path(mod_paths[0])
        if tp.exists():
            row.update(lesion_coverage(load_ras(tp) > 0, res["z_c"], res["anchors"], res["bbox"]))
        return row
    except Exception as e:  # noqa: BLE001
        return {"pid": pid, "error": repr(e)}


def save_visual(pid, out_png):
    """Lima anchor yang tersebar pada rentang anchor dan slice pusat untuk keempat modalitas (gaya naskah)."""
    from matplotlib.figure import Figure      # tanpa pyplot: tidak mengubah backend notebook

    from src.viz import NASKAH_DPI, NASKAH_W, it, naskah
    d = np.load(paths.img_file(pid))
    x, center, anchors = d["x"].astype(np.float32), d["center"].astype(np.float32), d["anchors"]
    cols = np.linspace(0, len(anchors) - 1, 5).round().astype(int).tolist()
    with naskah():
        fig = Figure(figsize=(NASKAH_W, 3.9))
        axes = fig.subplots(4, len(cols) + 1)
        for i, mod in enumerate(MODALITIES):
            for j, a in enumerate(cols):
                axes[i, j].imshow(x[i, a, 1].T, cmap="gray", origin="lower", vmin=-2.5, vmax=2.5)
            axes[i, -1].imshow(center[i].T, cmap="gray", origin="lower", vmin=-2.5, vmax=2.5)
            axes[i, 0].text(-0.08, 0.5, mod, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=8.5)
        for j, a in enumerate(cols):
            axes[0, j].set_title(f"z = {int(anchors[a])}", fontsize=8)
        axes[0, -1].set_title(it("Slice") + f" pusat\nz = {int(d['z_c'])}", fontsize=8)
        for ax in axes.ravel():
            ax.axis("off")
        fig.tight_layout(w_pad=0.2, h_pad=0.2)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=NASKAH_DPI, bbox_inches="tight", pad_inches=0.03)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="hanya N pasien pertama (uji coba)")
    ap.add_argument("--visual-only", action="store_true", help="hanya gambar ulang visual check dari cache yang ada")
    args = ap.parse_args(argv)
    if args.visual_only:
        out_dir = paths.preprocess_dir()
        cov = pd.read_csv(out_dir / "lesion_coverage.csv").fillna({"error": ""})
        ok = cov[cov["error"] == ""]
        pick = ok["pid"].iloc[np.linspace(0, len(ok) - 1, num=min(PCFG["n_visual"], len(ok))).round().astype(int)]
        for pid in pick:
            save_visual(pid, out_dir / "visual" / f"{pid}.png")
        print(f"visual check: {out_dir / 'visual'}")
        return 0

    manifest = pd.read_csv(paths.manifest_csv())
    manifest = manifest[manifest["complete"] == 1].sort_values("pid")
    if args.limit:
        manifest = manifest.head(args.limit)
    paths.img_cache_dir().mkdir(parents=True, exist_ok=True)
    jobs = [(r["pid"], [paths.ROOT / r[f"path_{m}"] for m in MODALITIES], args.overwrite)
            for _, r in manifest.iterrows()]

    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, row in enumerate(ex.map(process_patient, jobs, chunksize=2), 1):
            rows.append(row)
            if row["error"]:
                print(f"[{i}/{len(jobs)}] {row['pid']} ERROR {row['error']}")
            elif i % 25 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {row['pid']}")

    out_dir = paths.preprocess_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    cov = pd.DataFrame(rows)
    cov.to_csv(out_dir / "lesion_coverage.csv", index=False)

    ok = cov[cov["error"] == ""]
    pick = ok["pid"].iloc[np.linspace(0, len(ok) - 1, num=min(PCFG["n_visual"], len(ok))).round().astype(int)]
    for pid in pick:
        save_visual(pid, out_dir / "visual" / f"{pid}.png")

    n_err = int((cov["error"] != "").sum())
    print(f"selesai: {len(ok)} pasien, {n_err} error")
    if "frac_voxels_in_used_slices" in cov:
        c = cov["frac_voxels_in_used_slices"].dropna()
        print(f"cakupan voxel tumor oleh slice anchor: median {c.median():.3f}, min {c.min():.3f}")
        covered = cov["max_tumor_slice_covered"].dropna().astype(float)
        print(f"slice tumor terbesar tercakup pada {covered.mean():.3f} pasien")
    print(f"visual check: {out_dir / 'visual'}")
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
