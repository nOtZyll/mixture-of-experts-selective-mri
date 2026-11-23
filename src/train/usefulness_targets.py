"""§9.4 Logit expert hasil cross-fit untuk target loss kegunaan.

Target q memakai probabilitas kelas sebenarnya p_i(y) tiap expert. Bila diambil dari expert Tahap 2 pada pasien
yang dipakai melatihnya, router belajar mengikuti kecocokan data train (Spearman ~0,9 pada pasien train,
0,05-0,21 pada pasien yang tidak dilihat; technical.md §9.4). Karena itu, per run: pasien train run itu dibagi
lagi menjadi 5 inner fold stratified; untuk tiap inner fold dan modalitas, expert baru (prosedur Tahap 2)
dilatih pada 4 inner fold lainnya selama jumlah epoch Tahap 2 terpilih outer fold itu, lalu memprediksi inner
fold-nya. Setiap pasien train mendapat tepat satu logit per modalitas dari expert yang tidak pernah melihatnya.

Expert yang dipakai metode saat training fusion dan saat inference TIDAK berubah; berkas ini hanya
dipakai untuk target loss kegunaan.

Output: outputs/checkpoints/{backbone}/outer{o}/usefulness/{run}.npz
        pids, logits (N_train, 4, 2), in_sample (logit expert Tahap 2, untuk perbandingan), fold, epochs
Jalankan:  python -m src.train.usefulness_targets --backbone dinov2_vitb14 [--outer 0 1]
"""
import argparse
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

from src import paths
from src.common import get_device, set_seed
from src.config import ALL_RUNS, BACKBONES, CFG, M, MODALITIES, OUTER_FOLDS, SEED, parse_outer
from src.data.datasets import FeatureBank
from src.data.splits import get_run, load_splits
from src.losses.wce import class_weights
from src.models.checkpoints import load_experts
from src.models.expert import Expert
from src.models.methods import PROPOSED_CONFIGS
from src.train.stage2_experts import chosen_epochs, fit_expert

S3 = CFG["stage3"]


def inner_folds(y: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Nomor inner fold (stratified) untuk tiap pasien train satu run."""
    fold = np.empty(len(y), dtype=int)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, b) in enumerate(skf.split(np.zeros(len(y)), y)):
        fold[b] = k
    return fold


def fit_fixed_epochs(expert: Expert, h_tr, y_tr, cw, epochs: int) -> Expert:
    """Prosedur Tahap 2 selama jumlah epoch tetap, tanpa data evaluasi."""
    fit_expert(expert, h_tr, y_tr, cw, epochs)
    return expert


def crossfit_logits(h: torch.Tensor, y: torch.Tensor, epochs, n_folds: int, seed: int, d_a: int,
                    fit=fit_fixed_epochs):
    """h (N, 4, d), y (N,): pasien train satu run; epochs: satu bilangan per modalitas.

    Kembalian (logits (N, 4, 2), fold (N,)). logits[n] berasal dari expert yang tidak dilatih pada pasien n.
    """
    fold = inner_folds(y.cpu().numpy(), n_folds, seed)
    fold_t = torch.from_numpy(fold).to(h.device)
    out = torch.full((len(y), M, 2), float("nan"), device=h.device)
    for k in range(n_folds):
        tr, te = fold_t != k, fold_t == k
        cw = class_weights(y[tr]).to(h.device)
        for i in range(M):
            set_seed(SEED)
            expert = Expert(h.shape[-1], d_a).to(h.device)
            fit(expert, h[tr, i], y[tr], cw, int(epochs[i]))
            with torch.no_grad():
                out[te, i] = expert(h[te, i])[1].float()
    return out, fold


def nll_true_class(logits: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    """Rata-rata -log p_i(y) per modalitas; logits (N, 4, 2)."""
    lp = F.log_softmax(logits.float(), -1)
    return (-lp.gather(-1, y.view(-1, 1, 1).expand(-1, M, 1)).squeeze(-1)).mean(0).cpu().numpy()


def build(bank: FeatureBank, splits: dict, backbone: str, outer: int, run: str, overwrite: bool = False) -> None:
    path = paths.usefulness_file(backbone, outer, run)
    if path.exists() and not overwrite:
        print(f"  outer{outer} {run}: sudah ada, dilewati")
        return
    r = get_run(splits, outer, run)
    tr = bank.index(r["train"])
    h, y = bank.h()[tr], bank.y[tr]
    epochs = chosen_epochs(backbone, outer)
    logits, fold = crossfit_logits(h, y, epochs, S3["usefulness_inner_folds"], CFG["seeds"]["split"],
                                   CFG["model"]["d_a"])
    assert not torch.isnan(logits).any(), f"outer{outer} {run}: ada pasien train tanpa logit cross-fit"
    with torch.no_grad():
        in_sample = load_experts(backbone, outer, run, bank.device)(h)[1].float()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, pids=np.array(r["train"]), logits=logits.cpu().numpy(), in_sample=in_sample.cpu().numpy(),
             fold=fold, epochs=np.array(epochs))
    a, b = nll_true_class(in_sample, y), nll_true_class(logits, y)
    print(f"  outer{outer} {run}: NLL kelas sebenarnya  "
          + "  ".join(f"{m} {x:.3f}->{z:.3f}" for m, x, z in zip(MODALITIES, a, b)) + "   (in-sample -> cross-fit)")


def usefulness_logits(bank: FeatureBank, splits: dict, backbone: str, name: str, outer: int, run: str):
    """(N_bank, 4, 2) di device: logit cross-fit untuk pasien train run itu, NaN untuk pasien lain.
    None bila metode tidak memakai loss kegunaan atau target masih in_sample."""
    if name not in PROPOSED_CONFIGS or S3["usefulness_target"] != "crossfit":
        return None
    path = paths.usefulness_file(backbone, outer, run)
    if not path.exists():
        raise SystemExit(f"{path} belum ada. Jalankan dulu: python -m src.train.usefulness_targets --backbone {backbone}")
    d = np.load(path)
    pids = d["pids"].tolist()
    assert pids == list(get_run(splits, outer, run)["train"]), \
        f"outer{outer} {run}: pasien berkas cross-fit tidak sama dengan train run"
    out = torch.full((len(bank), M, 2), float("nan"), device=bank.device)
    out[bank.index(pids)] = torch.from_numpy(d["logits"]).to(bank.device)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--outer", nargs="+", type=parse_outer, default=list(OUTER_FOLDS), help="0..4 atau full")
    ap.add_argument("--runs", nargs="+", default=list(ALL_RUNS))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    bank = FeatureBank(args.backbone, get_device(), with_centers=False)
    splits = load_splits()
    print(f"== {args.backbone}: logit cross-fit ({S3['usefulness_inner_folds']} inner fold) ==")
    for o in args.outer:
        for run in args.runs:
            build(bank, splits, args.backbone, o, run, args.overwrite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
