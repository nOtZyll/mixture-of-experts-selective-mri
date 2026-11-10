"""§17 Pemilihan pasien untuk analisis kualitatif, dengan kriteria yang ditetapkan sebelum hasil diperoleh.

  1. selisih probabilitas kelas 1 terbesar antara metode yang diusulkan (Top-p, nilai operasional)
     dan Post-Expert Gating, kondisi lengkap;
  2. 5% prediksi terburuk metode yang diusulkan: probabilitas kelas sebenarnya terendah
     (pasien uji kelima outer fold, gabungan).

Setiap pasien juga ditandai bila tumornya tidak terlihat oleh anchor (technical.md §3.1, dari
outputs/preprocess/tumor_slice_coverage.csv), supaya kesalahan akibat pemilihan slice dapat dipisahkan
dari kesalahan router. Penanda ini pasca-hoc (memakai segmentasi tumor), tidak pernah dipakai model.

Output: outputs/results/{backbone}/test/qualitative_disagreement.csv, qualitative_worst.csv,
        qualitative_tumor_not_seen.csv
        outputs/figures/{backbone}/qualitative_test/{pid}.png  (dengan --figures)
Jalankan:  python -m src.eval.qualitative --backbone dinov2_vitb14 [--figures]
"""
import argparse
import sys

import numpy as np
import pandas as pd

from src import paths
from src.common import FULL_PATTERN, pattern_str
from src.config import BACKBONES, CFG, MODALITIES
from src.data.datasets import load_manifest
from src.data.lesion_check import CURRENT, REGIONS
from src.eval.metrics import S_COLS, W_COLS, load_predictions
from src.eval.patterns import SET, load_main

FULL = pattern_str(FULL_PATTERN)
ECFG = CFG["eval"]


def per_patient(df: pd.DataFrame) -> pd.DataFrame:
    """Satu baris per pasien."""
    return df.groupby("pid").agg(y=("y", "first"), prob1=("prob1", "mean"),
                                 **{c: (c, "mean") for c in W_COLS + S_COLS})


def tumor_visibility():
    """Per pasien: porsi voxel tumor yang terlihat anchor (konfigurasi yang dipakai) dan penanda tidak terlihat.

    Kembalian None bila cek cakupan tumor belum dijalankan.
    """
    path = paths.preprocess_dir() / "tumor_slice_coverage.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    d = df[(df["n_anchors"] == CURRENT[0]) & (df["step"] == CURRENT[1]) & (df["error"].fillna("") == "")]
    vis = d.pivot_table(index="pid", columns="region", values="frac_voxels_seen", dropna=False)
    vis = vis.reindex(columns=list(REGIONS)).add_prefix("frac_seen_")
    vis["lesion_not_seen"] = vis["frac_seen_lesi"] == 0
    vis["core_not_seen"] = vis["frac_seen_core"] == 0          # NaN (tanpa label core) -> False
    return vis


def save_figure(pid: str, row: pd.Series, out_png):
    from matplotlib.figure import Figure      # tanpa pyplot: tidak mengubah backend notebook

    from src.data.images import load_patient_images
    _, center = load_patient_images(pid)
    fig = Figure(figsize=(3 * len(MODALITIES), 3.4))
    axes = fig.subplots(1, len(MODALITIES))
    for i, (ax, m) in enumerate(zip(axes, MODALITIES)):
        ax.imshow(center[i].astype(np.float32).T, cmap="gray", origin="lower", vmin=-2.5, vmax=2.5)
        ax.set_title(f"{m}\nw = {row[f'w_{m}']:.2f}, dijalankan {row[f'S_{m}']:.0%}", fontsize=9)
        ax.axis("off")
    note = ""
    if row.get("lesion_not_seen") == True or row.get("core_not_seen") == True:  # noqa: E712 (NaN -> False)
        note = "  [tumor tidak terlihat anchor]"
    fig.suptitle(f"{pid}  y = {int(row['y'])}  p(kelas 1) = {row['prob1']:.2f}{note}", fontsize=10)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True, choices=BACKBONES)
    ap.add_argument("--figures", action="store_true")
    args = ap.parse_args(argv)

    meta = load_manifest().set_index("pid")[["grade", "idh"]]
    vis = tumor_visibility()
    if vis is not None:
        meta = meta.join(vis)
    main_df = load_main(args.backbone)
    prop = main_df[(main_df["method"] == "proposed") & (main_df["rule"] == "top_p") & (main_df["pattern"] == FULL)]
    peg = load_predictions(args.backbone, SET, "post_expert_gating")
    peg = peg[(peg["rule"] == "none") & (peg["pattern"] == FULL)]

    # 1. selisih terbesar
    m = prop.merge(peg[["pid", "prob1"]], on="pid", suffixes=("", "_peg"))
    m["abs_diff"] = (m["prob1"] - m["prob1_peg"]).abs()
    dis = per_patient(prop).join(m.groupby("pid")[["abs_diff", "prob1_peg"]].mean()).join(meta)
    dis = dis.sort_values("abs_diff", ascending=False).head(ECFG["qualitative_top_n"])

    # 2. 5% terburuk
    prop = prop.assign(p_true=np.where(prop["y"] == 1, prop["prob1"], 1 - prop["prob1"]))
    allp = per_patient(prop).join(prop.groupby("pid")["p_true"].mean()).join(meta)
    allp["rank_worst"] = allp["p_true"].rank(method="first").astype(int)          # 1 = terburuk
    n_worst = int(np.ceil(ECFG["qualitative_worst_frac"] * len(allp)))
    allp["in_worst"] = allp["rank_worst"] <= n_worst
    worst = allp.sort_values("p_true").head(n_worst)

    res = paths.results_dir(args.backbone, SET)
    res.mkdir(parents=True, exist_ok=True)
    dis.to_csv(res / "qualitative_disagreement.csv")
    worst.to_csv(res / "qualitative_worst.csv")
    print(f"selisih terbesar ({len(dis)}):\n", dis[["y", "grade", "idh", "prob1", "prob1_peg", "abs_diff"]].round(3))
    print(f"\n{n_worst} prediksi terburuk:\n", worst[["y", "grade", "idh", "p_true"]].round(3))

    # 3. pasien yang tumornya tidak terlihat anchor: di mana posisi prediksinya?
    if vis is not None:
        ns = allp[allp["lesion_not_seen"].fillna(False) | allp["core_not_seen"].fillna(False)]
        cols = ["y", "grade", "idh", "lesion_not_seen", "core_not_seen", "frac_seen_lesi", "frac_seen_core",
                "p_true", "rank_worst", "in_worst"]
        ns = ns[cols].sort_values("rank_worst")
        ns.to_csv(res / "qualitative_tumor_not_seen.csv")
        print(f"\npasien dengan tumor tidak terlihat anchor ({len(ns)}); {int(ns['in_worst'].sum())} di antaranya "
              f"masuk {n_worst} prediksi terburuk (dari {len(allp)} pasien):\n", ns.round(3))
    else:
        print("\n(cek cakupan tumor belum dijalankan; penanda 'tumor tidak terlihat' dilewati)")

    if args.figures:
        fig_dir = paths.figures_dir(args.backbone) / f"qualitative_{SET}"
        for tag, table in (("disagreement", dis), ("worst", worst)):
            for pid, row in table.iterrows():
                save_figure(pid, row, fig_dir / f"{tag}_{pid}.png")
        print(f"gambar: {fig_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
