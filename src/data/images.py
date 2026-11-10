"""Pembaca cache citra 2.5D (cache/img). Tidak pernah membaca feature cache.

Dipakai oleh training (input router) dan oleh pengukuran biaya (§14).
"""
import numpy as np
import torch

from src import paths
from src.config import CFG

RCFG = CFG["model"]["router"]


def load_patient_images(pid: str):
    """Kembalian (x, center): (4, K, 3, 224, 224) dan (4, 224, 224), float16."""
    with np.load(paths.img_file(pid)) as d:
        return d["x"], d["center"]


def load_centers(pids) -> np.ndarray:
    """(N, 4, 224, 224) float16; hanya anggota 'center' dari tiap npz yang dibaca."""
    out = []
    for pid in pids:
        with np.load(paths.img_file(pid)) as d:
            out.append(d["center"])
    return np.stack(out)


def load_router_inputs(pids, rebuild: bool = False) -> np.ndarray:
    """(N, 4, R, h, w) float16 input router (§6.3), dibangun dari cache/img lalu disimpan di cache/router_input.npz.

    Dibangun ulang otomatis bila daftar pasien atau pengaturan router berubah.
    """
    from src.models.router import router_input

    path = paths.router_cache()
    meta = np.array([RCFG["n_anchors"], RCFG["downsample"], CFG["preprocess"]["n_anchors"]])
    if path.exists() and not rebuild:
        with np.load(path) as d:
            if d["pids"].tolist() == list(pids) and np.array_equal(d["meta"], meta):
                return d["rimg"]
    out = []
    for i, pid in enumerate(pids, 1):
        with np.load(paths.img_file(pid)) as d:
            x = torch.from_numpy(d["x"]).unsqueeze(0)
        out.append(router_input(x)[0].numpy().astype(np.float16))
        if i % 100 == 0 or i == len(pids):
            print(f"  input router [{i}/{len(pids)}]")
    rimg = np.stack(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, rimg=rimg, pids=np.array(list(pids)), meta=meta)
    return rimg
