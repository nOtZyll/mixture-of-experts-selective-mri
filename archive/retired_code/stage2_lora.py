"""§18.2 Tahap 2 dengan LoRA per modalitas (backbone 'dinov2_lora').

Per run (cv0..cv4, final), per modalitas i: LoRA set i (q, v di seluruh blok DINOv2) dilatih bersama adapter
dan expert head modalitas i. Backbone dijalankan pada setiap langkah karena feature berubah selama training.
Bobot dasar DINOv2 tetap frozen dan dipakai bersama. Early stopping pada validation WCE run itu.

Fase:
  train  latih LoRA + expert, simpan ke outputs/checkpoints/dinov2_lora/stage2/{run}_lora.pt (+ {run}.pt expert)
  cache  hitung feature tiap modalitas dengan LoRA miliknya untuk seluruh pasien
           -> cache/feat/dinov2_lora/{run}/{pid}.npy  (4, K, 768)
         dan feature silang (expert i pada modalitas j) pasien eval run itu -> {run}_cross.npz
         (untuk matriks spesialisasi)

Jalankan:  python -m src.train.stage2_lora                      (semua run, kedua fase)
           python -m src.train.stage2_lora --runs cv0 --phase train
Setelah selesai: python -m src.train.stage2_experts --backbone dinov2_lora --matrix-only
"""
import argparse
import copy
import sys
import time

import numpy as np
import torch

from src import paths
from src.common import autocast, get_device, now, set_seed
from src.config import ALL_RUNS, CFG, M, MODALITIES, SEED
from src.data.datasets import load_manifest
from src.data.splits import get_run, load_splits
from src.losses.wce import class_weights, weighted_ce
from src.models.backbone import build_backbone
from src.models.checkpoints import save_experts
from src.models.expert import Expert, ExpertSet, aggregate_slices
from src.models.lora import inject_lora, load_lora_state, lora_parameters, lora_state, reset_set, set_active

BACKBONE = "dinov2_lora"
LC = CFG["lora"]


def load_modality_images(pids, i: int) -> torch.Tensor:
    """(N, K, 3, H, W) float16 di CPU untuk modalitas i."""
    out = []
    for p in pids:
        with np.load(paths.img_file(p)) as d:
            out.append(d["x"][i])
    return torch.from_numpy(np.stack(out))


def build_lora_backbone(device) -> torch.nn.Module:
    model = inject_lora(build_backbone("dinov2_vitb14"), n_sets=M)
    return model.to(device).eval()          # DINOv2 tanpa dropout / batch norm: mode eval juga saat training


def embed(model, x: torch.Tensor, device, chunk: int, grad: bool = False) -> torch.Tensor:
    """x (n, K, 3, H, W) CPU -> feature per anchor (n, K, d) di device."""
    outs = []
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        for s in range(0, x.shape[0], chunk):
            xb = x[s: s + chunk].to(device, non_blocking=True).float()
            n, k = xb.shape[:2]
            with autocast(device):
                f = model(xb.reshape(n * k, *xb.shape[2:]))
            outs.append(f.float().reshape(n, k, -1))
    return torch.cat(outs)


def train_modality(model, i, imgs, tr, va, y, device, log=print) -> dict:
    """Latih LoRA set i + expert i. imgs: (N, K, 3, H, W) CPU; tr, va: indeks numpy; y: tensor (N,) di device."""
    set_seed(SEED)
    reset_set(model, i)
    set_active(model, i)
    expert = Expert(CFG["backbones"][BACKBONE]["dim"], CFG["model"]["d_a"]).to(device)
    opt = torch.optim.AdamW([{"params": lora_parameters(model, i), "lr": LC["lr_lora"]},
                             {"params": expert.parameters(), "lr": LC["lr_head"]}], weight_decay=LC["weight_decay"])
    cw = class_weights(y[tr]).to(device)
    P, mp = LC["batch_patients"], LC["micro_patients"]
    gen = torch.Generator().manual_seed(SEED)
    best, best_state, best_epoch, since, history = float("inf"), None, -1, 0, []

    for epoch in range(LC["max_epochs"]):
        t0 = time.perf_counter()
        expert.train()
        perm = tr[torch.randperm(len(tr), generator=gen).numpy()]
        train_loss = []
        for s in range(0, len(perm), P):
            batch = perm[s: s + P]
            opt.zero_grad(set_to_none=True)
            for ms in range(0, len(batch), mp):
                mb = batch[ms: ms + mp]
                h = aggregate_slices(embed(model, imgs[mb], device, chunk=mp, grad=True))
                loss = weighted_ce(expert(h)[1], y[mb], cw) * (len(mb) / len(batch))
                loss.backward()
                train_loss.append(loss.item() * len(batch) / len(mb))
            opt.step()

        expert.eval()
        with torch.no_grad():
            h_va = aggregate_slices(embed(model, imgs[va], device, chunk=2 * mp))
            val = weighted_ce(expert(h_va)[1], y[va], cw).item()
        history.append({"epoch": epoch, "train_wce": float(np.mean(train_loss)), "val_wce": val})
        log(f"    {MODALITIES[i]:<5} epoch {epoch:3d}  train {history[-1]['train_wce']:.4f}  val {val:.4f}  "
            f"({time.perf_counter() - t0:.0f} s)")
        if val < best:
            best, best_epoch, since = val, epoch, 0
            best_state = {"lora": lora_state(model, i), "expert": copy.deepcopy(expert.state_dict())}
        else:
            since += 1
            if since >= LC["patience"]:
                break

    load_lora_state(model, i, best_state["lora"])
    expert.load_state_dict(best_state["expert"])
    return {"lora": best_state["lora"], "expert": {k: v.cpu() for k, v in expert.state_dict().items()},
            "log": {"best_val_wce": best, "best_epoch": best_epoch, "epochs_run": len(history), "history": history}}


def _load_ckpt(run):
    p = paths.lora_ckpt(BACKBONE, run)
    return torch.load(p, map_location="cpu", weights_only=False) if p.exists() else {"lora": {}, "experts": {}, "logs": {}}


def phase_train(runs, splits, pids, y, device, overwrite: bool):
    model = build_lora_backbone(device)
    pid_idx = {p: k for k, p in enumerate(pids)}
    for i, mod in enumerate(MODALITIES):
        todo = [r for r in runs if overwrite or i not in _load_ckpt(r)["lora"]]
        if not todo:
            print(f"{mod}: semua run sudah dilatih")
            continue
        print(f"\n== {mod}: memuat citra ==")
        imgs = load_modality_images(pids, i)
        for run in todo:
            r = get_run(splits, run)
            tr = np.array([pid_idx[p] for p in r["train"]])
            va = np.array([pid_idx[p] for p in r["val"]])
            print(f"  {run} / {mod}: train {len(tr)}, val {len(va)}")
            res = train_modality(model, i, imgs, tr, va, y, device)
            ck = _load_ckpt(run)
            ck["lora"][i], ck["experts"][i], ck["logs"][mod] = res["lora"], res["expert"], res["log"]
            paths.lora_ckpt(BACKBONE, run).parent.mkdir(parents=True, exist_ok=True)
            torch.save(ck, paths.lora_ckpt(BACKBONE, run))
            print(f"  {run} / {mod}: val WCE {res['log']['best_val_wce']:.4f} (epoch {res['log']['best_epoch']})")
        del imgs

    for run in runs:                                    # rakit ExpertSet bila keempat modalitas sudah ada
        ck = _load_ckpt(run)
        if len(ck["experts"]) == M:
            experts = ExpertSet(CFG["backbones"][BACKBONE]["dim"], CFG["model"]["d_a"])
            for i in range(M):
                experts[i].load_state_dict(ck["experts"][i])
            save_experts(experts, BACKBONE, run, {"run": run, "seed": SEED, "logs": ck["logs"], "created": now()})


def phase_cache(runs, splits, pids, device, chunk: int = 8):
    model = build_lora_backbone(device)
    states = {}
    for run in runs:
        ck = _load_ckpt(run)
        if len(ck["lora"]) < M:
            raise SystemExit(f"{run}: LoRA belum lengkap untuk keempat modalitas; jalankan --phase train dulu")
        states[run] = ck["lora"]
    pid_idx = {p: k for k, p in enumerate(pids)}
    K = CFG["preprocess"]["n_anchors"]
    own = {run: np.zeros((len(pids), M, K, CFG["backbones"][BACKBONE]["dim"]), np.float16) for run in runs}
    cross = {}
    for j, mod in enumerate(MODALITIES):
        print(f"\n== cache {mod}: memuat citra ==")
        imgs = load_modality_images(pids, j)
        for run in runs:
            for i in range(M):
                load_lora_state(model, i, states[run][i])
            set_active(model, j)
            own[run][:, j] = embed(model, imgs, device, chunk).cpu().numpy().astype(np.float16)
            ev = np.array([pid_idx[p] for p in get_run(splits, run)["eval"]])
            if run not in cross:
                cross[run] = np.zeros((M, M, len(ev), own[run].shape[-1]), np.float32)
            for i in range(M):
                set_active(model, i)
                cross[run][i, j] = aggregate_slices(embed(model, imgs[ev], device, chunk)).cpu().numpy()
            print(f"  {run} / {mod} selesai")
        del imgs
    for run in runs:
        d = paths.feat_dir(BACKBONE, run)
        d.mkdir(parents=True, exist_ok=True)
        for k, p in enumerate(pids):
            np.save(d / f"{p}.npy", own[run][k])
        np.savez(paths.cross_feat_file(BACKBONE, run), feat=cross[run],
                 pids=np.array(get_run(splits, run)["eval"]))
        print(f"tersimpan: {d}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=list(ALL_RUNS))
    ap.add_argument("--phase", choices=["train", "cache", "all"], default="all")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    device = get_device()
    splits = load_splits()
    m = load_manifest()
    pids = m["pid"].tolist()
    y = torch.tensor(m["y"].to_numpy(), dtype=torch.long, device=device)
    if args.phase in ("train", "all"):
        phase_train(args.runs, splits, pids, y, device, args.overwrite)
    if args.phase in ("cache", "all"):
        phase_cache(args.runs, splits, pids, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
