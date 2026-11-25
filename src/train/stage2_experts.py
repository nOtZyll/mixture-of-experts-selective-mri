"""§10.2 Tahap 2: spesialisasi expert + matriks spesialisasi (gerbang sebelum Tahap 3), per outer fold.

Satu seed. Expert = adapter + head di atas feature cache backbone frozen. Per outer fold:
  1. kurva  tiap run inner (cv0..cv4) x modalitas dilatih max_epochs sambil merekam WCE fold eval-nya;
            jumlah epoch tiap modalitas = argmin kurva gabungan yang dihaluskan (src.train.epochs)
  2. latih  run cv0..cv4 dan final dengan jumlah epoch TETAP itu (tanpa early stopping); final = refit di dev
  3. gerbang matriks spesialisasi dari prediksi out-of-fold inner CV (seluruh pasien dev):
            AUC[i, j] = AUC expert i yang diberi feature modalitas j; lulus jika diagonal terbesar di barisnya
Expert dipakai bersama oleh seluruh metode pada run yang sama. Pasien uji outer fold tidak pernah dipakai.

Output: outputs/checkpoints/{backbone}/outer{o}/stage2/{run}.pt, .../stage2/epochs.json
        outputs/results/{backbone}/stage2/outer{o}_specialization.json
Jalankan:  python -m src.train.stage2_experts --backbone dinov2_vitb14 [--outer 0 1]
"""
import argparse
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from src import paths
from src.common import get_device, load_json, now, save_json, set_seed
from src.config import ALL_RUNS, BACKBONES, CFG, CV_RUNS, M, MODALITIES, OUTER_FOLDS, SEED, parse_outer
from src.data.datasets import FeatureBank
from src.data.splits import get_run, load_splits
from src.losses.wce import class_weights, weighted_ce
from src.models.checkpoints import load_experts, save_experts
from src.models.expert import Expert, ExpertSet
from src.train.epochs import choose_epochs

S2 = CFG["stage2"]


def fit_expert(expert: Expert, h_tr, y_tr, cw, epochs: int, h_ev=None, y_ev=None, train_curve: list | None = None) -> list:
    """AdamW, WCE, batch 32, tepat `epochs` epoch. Bila h_ev diberikan, kembalian = WCE eval tiap epoch
    (hanya direkam, tidak memengaruhi training). Bila train_curve (list) diberikan, WCE seluruh pasien train
    (mode eval, setelah tiap epoch) ditambahkan ke list itu; dipakai untuk gambar kurva training saja."""
    opt = torch.optim.AdamW(expert.parameters(), lr=S2["lr"], weight_decay=S2["weight_decay"])
    curve = []
    n = len(y_tr)
    for _ in range(int(epochs)):
        expert.train()
        perm = torch.randperm(n, device=h_tr.device)
        for i in range(0, n, S2["batch_size"]):
            b = perm[i: i + S2["batch_size"]]
            loss = weighted_ce(expert(h_tr[b])[1], y_tr[b], cw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if h_ev is not None or train_curve is not None:
            expert.eval()
            with torch.no_grad():
                if h_ev is not None:
                    curve.append(weighted_ce(expert(h_ev)[1], y_ev, cw).item())
                if train_curve is not None:
                    train_curve.append(weighted_ce(expert(h_tr)[1], y_tr, cw).item())
    expert.eval()
    return curve


def select_epochs(bank: FeatureBank, splits: dict, backbone: str, outer: int) -> dict:
    """Kurva inner CV tiap modalitas dan jumlah epoch terpilih. Disimpan ke stage2/epochs.json."""
    h, d_a = bank.h(), CFG["model"]["d_a"]
    curves = {m: [] for m in MODALITIES}
    sizes = []
    for run in CV_RUNS:
        idx = bank.run_index(get_run(splits, outer, run))
        tr, ev = idx["train"], idx["eval"]
        cw = class_weights(bank.y[tr]).to(bank.device)
        sizes.append(len(ev))
        for i, m in enumerate(MODALITIES):
            set_seed(SEED)
            expert = Expert(bank.d, d_a).to(bank.device)
            curves[m].append(fit_expert(expert, h[tr, i], bank.y[tr], cw, S2["max_epochs"], h[ev, i], bank.y[ev]))
    out = {"created": now(), "backbone": backbone, "outer": outer, "sizes": sizes, "modalities": {}}
    for m in MODALITIES:
        sel = choose_epochs(curves[m], sizes)
        out["modalities"][m] = {**sel, "per_fold": curves[m]}
        print(f"  outer{outer} {m:<5} epoch {sel['epochs']:3d}  WCE inner CV {sel['value']:.4f}"
              + ("  (PERINGATAN: epoch terakhir; max_epochs mungkin kurang)" if sel["at_cap"] else ""))
    save_json(out, paths.stage2_epochs_json(backbone, outer))
    return out


def chosen_epochs(backbone: str, outer: int) -> list[int]:
    """Jumlah epoch terpilih tiap modalitas (urutan MODALITIES)."""
    path = paths.stage2_epochs_json(backbone, outer)
    if not path.exists():
        raise SystemExit(f"{path} belum ada. Jalankan Tahap 2 dulu (python -m src.train.stage2_experts).")
    j = load_json(path)["modalities"]
    return [int(j[m]["epochs"]) for m in MODALITIES]


def run_stage2(bank: FeatureBank, splits: dict, backbone: str, outer: int, run: str, epochs: list[int]):
    """Adapter + head per modalitas untuk satu run, jumlah epoch tetap."""
    r = get_run(splits, outer, run)
    tr = bank.index(r["train"])
    h = bank.h()
    cw = class_weights(bank.y[tr]).to(bank.device)
    experts = ExpertSet(bank.d, CFG["model"]["d_a"]).to(bank.device)
    for i in range(M):
        set_seed(SEED)                          # inisialisasi dan urutan batch sama dengan run kurva
        experts.experts[i] = Expert(bank.d, CFG["model"]["d_a"]).to(bank.device)
        fit_expert(experts[i], h[tr, i], bank.y[tr], cw, epochs[i])
    save_experts(experts, backbone, outer, run, {"outer": outer, "run": run, "seed": SEED,
                                                 "epochs": dict(zip(MODALITIES, epochs)), "created": now()})


# ---------------------------------------------------------------------------------------------
# Matriks spesialisasi dari prediksi out-of-fold inner CV
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def oof_cross_probs(bank: FeatureBank, splits: dict, backbone: str, outer: int):
    """Kembalian P (4, 4, N_dev) prob kelas 1, y (N_dev,), fold (N_dev,), pids."""
    Ps, ys, folds, pids = [], [], [], []
    h = bank.h()
    for k, run in enumerate(CV_RUNS):
        r = get_run(splits, outer, run)
        experts = load_experts(backbone, outer, run, bank.device)
        hj = h[bank.index(r["eval"])]                                         # (n, 4, d)
        P = torch.stack([torch.stack([torch.softmax(experts[i](hj[:, j])[1].float(), -1)[:, 1] for j in range(M)])
                         for i in range(M)])
        Ps.append(P.cpu().numpy())
        ys.append(bank.y[bank.index(r["eval"])].cpu().numpy())
        folds += [k] * len(r["eval"])
        pids += list(r["eval"])
    return np.concatenate(Ps, axis=-1), np.concatenate(ys), np.array(folds), pids


def auc_rows(y: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """AUC per baris (Mann-Whitney, rank rata-rata untuk ties). y, scores: (B, N)."""
    r = rankdata(scores, axis=-1)
    pos = y == 1
    n1 = pos.sum(-1)
    n0 = y.shape[-1] - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((r * pos).sum(-1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_matrix(P, y):
    return np.array([[auc_rows(y[None], P[i, j][None])[0] for j in range(M)] for i in range(M)])


def compute_specialization(bank: FeatureBank, splits: dict, backbone: str, outer: int, n_boot: int = 1000) -> dict:
    P, y, fold, pids = oof_cross_probs(bank, splits, backbone, outer)
    A = auc_matrix(P, y)
    per_fold = [auc_matrix(P[..., fold == k], y[fold == k]).tolist() for k in range(len(CV_RUNS))]

    rng = np.random.default_rng(CFG["seeds"]["bootstrap"])
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    yb = y[idx]
    Ab = np.stack([np.stack([auc_rows(yb, P[i, j][idx]) for j in range(M)], -1) for i in range(M)], 1)  # (B,4,4)
    margins = {}
    for i, m in enumerate(MODALITIES):
        obs = A[i, i] - np.delete(A[i], i).max()
        mb = Ab[:, i, i] - np.delete(Ab[:, i, :], i, axis=1).max(axis=1)
        margins[m] = {"margin": float(obs), "ci_low": float(np.nanpercentile(mb, 2.5)),
                      "ci_high": float(np.nanpercentile(mb, 97.5)), "p_pass": float(np.nanmean(mb >= 0))}

    row = [bool(A[i, i] >= A[i].max()) for i in range(M)]
    col = [bool(A[j, j] >= A[:, j].max()) for j in range(M)]
    off = A[~np.eye(M, dtype=bool)]
    out = {"created": now(), "backbone": backbone, "outer": outer, "set": "inner_oof", "n_patients": int(len(y)),
           "auc_matrix": A.tolist(), "per_fold": per_fold, "row_passed": row, "passed": all(row),
           "column_passed": col, "diag_mean": float(np.diag(A).mean()), "offdiag_mean": float(off.mean()),
           "margins": margins,
           "note": "gerbang = per baris pada matriks OOF inner CV; per kolom dan IK bootstrap hanya pendukung"}
    save_json(out, paths.specialization_json(backbone, outer))

    print(f"  matriks spesialisasi outer{outer} ({len(y)} pasien dev): {'LULUS' if out['passed'] else 'GAGAL'}  "
          f"diagonal {out['diag_mean']:.3f}, luar {out['offdiag_mean']:.3f}")
    print(pd.DataFrame(A, index=[f"expert {m}" for m in MODALITIES],
                       columns=[f"in {m}" for m in MODALITIES]).round(3).to_string())
    return out


def require_specialization(backbone: str, outer: int) -> None:
    """Gerbang §10.2: Tahap 3 outer fold ini tidak dijalankan bila matriks spesialisasinya gagal."""
    path = paths.specialization_json(backbone, outer)
    if not path.exists():
        raise SystemExit(f"{path} belum ada. Jalankan Tahap 2 dulu.")
    if not load_json(path)["passed"]:
        raise SystemExit(f"{backbone} outer{outer}: matriks spesialisasi tidak lulus. Periksa penyebabnya sebelum "
                         "Tahap 3 (atau pakai --ignore-gate secara sadar dan catat alasannya).")


def run_outer(bank: FeatureBank, splits: dict, backbone: str, outer: int, overwrite: bool = False) -> dict:
    """Langkah 1-3 untuk satu outer fold; bagian yang sudah ada dilewati."""
    if overwrite or not paths.stage2_epochs_json(backbone, outer).exists():
        select_epochs(bank, splits, backbone, outer)
    epochs = chosen_epochs(backbone, outer)
    for run in ALL_RUNS:
        p = paths.stage2_ckpt(backbone, outer, run)
        if p.exists() and not overwrite:
            continue
        run_stage2(bank, splits, backbone, outer, run, epochs)
    print(f"  outer{outer}: expert {', '.join(ALL_RUNS)} dengan epoch {dict(zip(MODALITIES, epochs))}")
    return compute_specialization(bank, splits, backbone, outer)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--outer", nargs="+", type=parse_outer, default=list(OUTER_FOLDS), help="0..4 atau full")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    bank = FeatureBank(args.backbone, get_device(), with_centers=False)
    splits = load_splits()
    passed = True
    for o in args.outer:
        print(f"== {args.backbone} / outer{o} ==")
        passed &= run_outer(bank, splits, args.backbone, o, args.overwrite)["passed"]
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
