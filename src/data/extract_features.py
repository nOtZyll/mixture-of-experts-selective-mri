"""§4 Tahap 1: ekstraksi feature dengan frozen backbone, sekali saja.

Output: cache/feat/{backbone}/{pid}.npy  (4, 24, d) float16
Jalankan:  python -m src.data.extract_features --backbone dinov2_vitb14
           python -m src.data.extract_features --backbone resnet34
"""
import argparse
import sys
import time

import numpy as np
import torch

from src import paths
from src.common import autocast, get_device
from src.config import BACKBONES
from src.data.datasets import load_manifest
from src.data.images import load_patient_images
from src.models.backbone import assert_frozen, load_backbone


@torch.no_grad()
def extract_patient(backbone, x: np.ndarray, device, batch: int = 64) -> np.ndarray:
    """x: (4, K, 3, 224, 224) -> (4, K, d); K = jumlah anchor (24)."""
    n_mod, n_anc = x.shape[:2]
    flat = torch.from_numpy(x.reshape(n_mod * n_anc, *x.shape[2:]))
    out = []
    for i in range(0, len(flat), batch):
        xb = flat[i: i + batch].to(device, non_blocking=True).float()
        with autocast(device):
            out.append(backbone(xb).float().cpu())
    feat = torch.cat(out).reshape(n_mod, n_anc, -1)
    return feat.numpy().astype(np.float16)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args(argv)

    device = get_device()
    backbone = load_backbone(args.backbone, device)
    assert_frozen(backbone)
    out_dir = paths.feat_dir(args.backbone)
    out_dir.mkdir(parents=True, exist_ok=True)

    pids = load_manifest()["pid"].tolist()
    t0 = time.perf_counter()
    for i, pid in enumerate(pids, 1):
        out = paths.feat_file(args.backbone, pid)
        if out.exists() and not args.overwrite:
            continue
        x, _ = load_patient_images(pid)
        np.save(out, extract_patient(backbone, x, device, args.batch))
        if i % 25 == 0 or i == len(pids):
            print(f"[{i}/{len(pids)}] {pid}  {time.perf_counter() - t0:.0f} s")
    print(f"selesai: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
