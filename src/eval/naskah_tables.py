"""Tabel 4.1 sampai 4.13 naskah skripsi Bab IV, disusun dari hasil yang tersimpan di outputs/ (tanpa training).

Setiap fungsi tabel_4_x mengembalikan DataFrame berisi teks persis seperti sel tabel naskah: koma desimal, titik
pemisah ribuan, dan nama metode naskah. Notebook menampilkan tabel ini di bawah judul "Tabel 4.x".

Jalankan:  python -m src.eval.naskah_tables            (cetak ketiga belas tabel)
"""
import sys

import numpy as np
import pandas as pd

from src import paths
from src.common import load_json
from src.config import CFG, MODALITIES, OUTER_FOLDS
from src.data.splits import load_splits

MAIN = "dinov2_vitb14"
COMP = ["concat_fusion", "post_expert_gating", "static_weight_gating"]
NAMA = {"concat_fusion": "Concatenation Fusion", "post_expert_gating": "Post-Expert Gating",
        "static_weight_gating": "Static-Weight Gating", "single_modality": "T1c tunggal (acuan)",
        "proposed_threshold": "Aturan threshold", "proposed_top_k": "Aturan Top-k",
        "pre_execution_gating": "Seluruh expert (p = 1,0)", "proposed_top_p": "Selective Expert Execution",
        "proposed_entropy": "Entropy regularizer", "proposed_curriculum": "Curriculum learning"}
MODEL = [f"Outer fold {o + 1}" for o in OUTER_FOLDS] + ["Final model"]


def koma(x, d=3) -> str:
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def ribuan(x) -> str:
    return f"{x:,.0f}".replace(",", ".")


def auc_ik(r, pemisah="–") -> str:
    """AUC beserta confidence interval 95%: '0,892 (0,857–0,923)'."""
    return f"{koma(r['auc'])} ({koma(r['auc_low'])}{pemisah}{koma(r['auc_high'])})"


def rentang(nilai) -> str:
    lo, hi = int(min(nilai)), int(max(nilai))
    return str(lo) if lo == hi else f"{lo}–{hi}"


def _perf(backbone, split, kind):
    return pd.read_csv(paths.results_dir(backbone, split) / f"performance_{kind}.csv").set_index("label")


# ------------------------------------------------------------------------------------------ 4.4 Preprocessing
def tabel_4_1() -> pd.DataFrame:
    """Cakupan Tumor pada Setiap Calon Jumlah Anchor (outputs/eda/slice_profiles.npz, jarak 3 slice)."""
    from src.data import eda
    step = CFG["preprocess"]["anchor_step"]
    calon = list(range(16, 37, 4))
    cov = eda.coverage_table(eda.load_profiles(), [(n, step) for n in calon])
    tidak = cov.groupby(["n_anchors", "region"])["none_seen"].sum().unstack()
    return pd.DataFrame({"Jumlah Anchor": [str(n) for n in calon],
                         "Rentang": [f"{n * step} mm" for n in calon],
                         "Area Abnormal Tidak Tercakup": [f"{tidak.loc[n, 'lesi']} pasien" for n in calon],
                         "Inti Tumor Tidak Tercakup": [f"{tidak.loc[n, 'core']} pasien" for n in calon],
                         "Biaya Relatif": [koma(n / calon[0], 2) + "×" for n in calon]})


def tabel_4_2() -> pd.DataFrame:
    """Jumlah Pasien pada Setiap Bagian Data Splitting (splits/folds.json, label dari prediksi pasien uji)."""
    s = load_splits()
    pred = pd.read_parquet(paths.outputs() / "predictions" / MAIN / "test" / "proposed.parquet")
    y = pred.drop_duplicates("pid").set_index("pid")["y"]

    def hitung(daftar):
        n0 = [int((y[list(p)] == 0).sum()) for p in daftar]
        return rentang([len(p) for p in daftar]), rentang(n0), rentang([len(p) - a for p, a in zip(daftar, n0)])

    baris = [("Test set setiap outer fold", [f["test"] for f in s["outer"]], "Evaluasi"),
             ("Development set setiap outer fold", [f["dev"] for f in s["outer"]], "Training dan pemilihan"),
             ("Inner fold validasi", [g["eval"] for f in s["outer"] for g in f["inner"]], "Pemilihan"),
             ("Final model: data di luar test set", [s["sep"]["dev"]], "Pemilihan dan training"),
             ("Final model: test set", [s["sep"]["test"]], "Pengujian")]
    return pd.DataFrame([(nama, *hitung(d), peran) for nama, d, peran in baris],
                        columns=["Bagian", "Pasien", "Derajat 2–3", "Derajat 4", "Peran"])


# --------------------------------------------------------------------------------- 4.5–4.6 Training
def _stabilitas(backbone):
    """Ringkasan pemilihan kelima outer fold (outputs/results/<b>/final_model/stability.csv)."""
    return pd.read_csv(paths.results_dir(backbone) / "final_model" / "stability.csv").set_index("model")


def tabel_4_3(backbone=MAIN) -> pd.DataFrame:
    """Jumlah Epoch Tahap Spesialisasi: outer fold dari stability.csv, final model dari kurva stage2_sep.json."""
    st = _stabilitas(backbone)
    rows = [[str(int(st.loc[f"outer {o}", f"epoch Tahap 2 {m}"])) for m in MODALITIES] for o in OUTER_FOLDS]
    sep = load_json(paths.results_dir(backbone) / "training_curves" / "stage2_sep.json")["modalities"]
    rows.append([str(int(sep[m]["epochs"])) for m in MODALITIES])
    return pd.DataFrame(rows, columns=MODALITIES).set_axis(MODEL).rename_axis("Model").reset_index()


def tabel_4_4(backbone=MAIN) -> pd.DataFrame:
    """AUC Expert pada Nested Cross-Validation (outputs/results/<b>/test/expert_auc.csv)."""
    e = pd.read_csv(paths.results_dir(backbone, "test") / "expert_auc.csv")
    return pd.DataFrame({"Expert": e["expert"], "AUC": e["auc"].map(koma),
                         "Confidence Interval 95%": [f"{koma(a)} sampai {koma(b)}"
                                                     for a, b in zip(e["auc_low"], e["auc_high"])]})


def tabel_4_5(backbone=MAIN) -> pd.DataFrame:
    """Hasil Pemilihan Strategi Training Router (outputs/selection dan outputs/tuning, outer fold dan sep)."""
    rows = []
    for outer in [*OUTER_FOLDS, "sep"]:
        sel = load_json(paths.selection_json(backbone, outer))
        tun = load_json(paths.tuning_json(backbone, outer, sel["selected"]))
        rows.append([koma(sel["L_cv"]["proposed_entropy"], 4), koma(sel["L_cv"]["proposed_curriculum"], 4),
                     NAMA[sel["selected"]], str(tun["best_epochs"]), koma(tun["best_params"]["lambda_use"], 2)])
    return pd.DataFrame(rows, columns=["Objective Entropy Regularizer", "Objective Curriculum Learning",
                                       "Strategi Terpilih", "Epoch", "Koefisien Usefulness Loss"]
                        ).set_axis(MODEL).rename_axis("Model").reset_index()


def tabel_4_6(backbone=MAIN) -> pd.DataFrame:
    """Nilai Operasional pada Setiap Outer Fold (outputs/operating_points/<b>/outer*.json dan sep.json)."""
    rows = []
    for outer in [*OUTER_FOLDS, "sep"]:
        op = load_json(paths.operating_points_json(backbone, outer))
        c, kurva = op["chosen"], op["curves"]["top_p"]
        auc_p = kurva["auc"][kurva["values"].index(c["top_p"])]
        rows.append([koma(c["top_p"], 2), str(c["top_k"]), koma(c["threshold"], 2),
                     koma(op["reference_auc"]), koma(auc_p)])
    return pd.DataFrame(rows, columns=["Top-p", "Top-k", "Threshold", "AUC Acuan Inner Fold",
                                       "AUC Top-p Inner Fold"]).set_axis(MODEL).rename_axis("Model").reset_index()


# ------------------------------------------------------------------------------- 4.7–4.9 Hasil nested CV
def tabel_4_7(backbone=MAIN) -> pd.DataFrame:
    """Performa Klasifikasi pada Kondisi Lengkap (outputs/results/<b>/test/performance_full.csv)."""
    p = _perf(backbone, "test", "full")
    urut = COMP + ["single_modality", "proposed_threshold", "proposed_top_k", "pre_execution_gating", "proposed_top_p"]
    return pd.DataFrame([[NAMA[l], auc_ik(p.loc[l]), koma(p.loc[l, "mean_experts"], 2), koma(p.loc[l, "macro_f1"]),
                          koma(p.loc[l, "balanced_accuracy"])] for l in urut],
                        columns=["Metode", "AUC (Confidence Interval 95%)", "Expert", "Macro F1",
                                 "Balanced Accuracy"])


def tabel_4_8(backbone=MAIN) -> pd.DataFrame:
    """Performa Klasifikasi Rata-Rata 15 Pola Ketersediaan (outputs/results/<b>/test/performance_mean15.csv)."""
    p = _perf(backbone, "test", "mean15")
    return pd.DataFrame([[NAMA[l], auc_ik(p.loc[l]), koma(p.loc[l, "mean_experts"], 2), koma(p.loc[l, "macro_f1"])]
                         for l in COMP + ["proposed_top_p"]],
                        columns=["Metode", "AUC (Confidence Interval 95%)", "Expert", "Macro F1"])


def biaya_nested(backbone=MAIN) -> pd.DataFrame:
    """Biaya kelima outer fold (outputs/results/<b>/cost_outer/*.csv) dirata-ratakan per metode dan pola."""
    d = paths.results_dir(backbone) / "cost_outer"
    lat = pd.concat([pd.read_csv(d / f"cost_latency_outer{o}.csv", dtype={"pattern": str}) for o in OUTER_FOLDS])
    flo = pd.concat([pd.read_csv(d / f"cost_flops_outer{o}.csv", dtype={"pattern": str}) for o in OUTER_FOLDS])
    a = lat.groupby(["label", "pattern"])[["mean_experts", "batch1_median_ms", "throughput_batch16_per_s",
                                            "router_batch1_median_ms"]].mean()
    b = flo.groupby(["label", "pattern"])["gflops_per_patient_mean"].mean()
    return a.join(b).reset_index()


def tabel_4_9(backbone=MAIN) -> pd.DataFrame:
    """Biaya Komputasi pada Nested Cross-Validation: rata-rata kelima outer fold, lengkap dan rata-rata 15 pola."""
    c = biaya_nested(backbone)
    rows = []
    for l in COMP + ["single_modality", "proposed_top_p"]:
        d = c[c["label"] == l].set_index("pattern")
        f = d.loc["1111"]
        rows.append([NAMA[l], koma(f["mean_experts"], 2), koma(f["batch1_median_ms"], 1),
                     ribuan(f["gflops_per_patient_mean"]), koma(d["batch1_median_ms"].mean(), 1),
                     ribuan(d["gflops_per_patient_mean"].mean())])
    return pd.DataFrame(rows, columns=["Metode", "Expert Lengkap", "Latency Lengkap (ms)", "GFLOPs Lengkap",
                                       "Latency 15 Pola (ms)", "GFLOPs 15 Pola"])


# ------------------------------------------------------------------------- 4.10–4.11 Final model (test terpisah)
def tabel_4_10(backbone=MAIN) -> pd.DataFrame:
    """Biaya Komputasi Final Model pada Kondisi Lengkap (outputs/results/<b>/sep_refit/cost_latency.csv)."""
    c = pd.read_csv(paths.results_dir(backbone, "sep_refit") / "cost_latency.csv", dtype={"pattern": str})
    c = c[c["pattern"] == "1111"].set_index("label")
    return pd.DataFrame([[NAMA[l], f"{c.loc[l, 'mean_experts']:.0f}", koma(c.loc[l, "batch1_median_ms"], 1),
                          koma(c.loc[l, "batch16_median_ms"], 1), koma(c.loc[l, "throughput_batch1_per_s"], 1),
                          koma(c.loc[l, "throughput_batch16_per_s"], 1)]
                         for l in COMP + ["pre_execution_gating", "proposed_top_p"]],
                        columns=["Metode", "Expert", "Latency Batch 1 (ms)", "Latency Batch 16 (ms)",
                                 "Throughput Batch 1 (pasien/s)", "Throughput Batch 16 (pasien/s)"])


def tabel_4_11(backbone=MAIN) -> pd.DataFrame:
    """Performa Final Model pada Test Set dengan Kondisi Lengkap (outputs/results/<b>/sep_refit/performance_full.csv)."""
    p = _perf(backbone, "sep_refit", "full")
    return pd.DataFrame([[NAMA[l], auc_ik(p.loc[l]), koma(p.loc[l, "mean_experts"], 2),
                          f"{koma(p.loc[l, 'precision_0'])} / {koma(p.loc[l, 'precision_1'])}",
                          f"{koma(p.loc[l, 'recall_0'])} / {koma(p.loc[l, 'recall_1'])}",
                          koma(p.loc[l, "macro_f1"]), koma(p.loc[l, "balanced_accuracy"])]
                         for l in COMP + ["single_modality", "proposed_top_p"]],
                        columns=["Metode", "AUC (Confidence Interval 95%)", "Expert", "Precision Derajat 2–3 / 4",
                                 "Recall Derajat 2–3 / 4", "Macro F1", "Balanced Accuracy"])


# ------------------------------------------------------------------------------------- 4.12–4.13 Subgroup IDH
def _subgroup(backbone):
    res = paths.results_dir(backbone, "test")
    full = pd.read_csv(res / "subgroup_full.csv").set_index(["idh", "label"])
    n = pd.read_csv(res / "subgroup_counts.csv").set_index("idh")
    n.columns = [int(c) for c in n.columns]
    return full, n


def tabel_4_12(backbone=MAIN) -> pd.DataFrame:
    """AUC Kondisi Lengkap Menurut Status IDH (outputs/results/<b>/test/subgroup_full.csv)."""
    full, n = _subgroup(backbone)
    return pd.DataFrame([[NAMA[l], auc_ik(full.loc[("mutant", l)]), auc_ik(full.loc[("wildtype", l)])]
                         for l in COMP + ["single_modality", "proposed_top_p"]],
                        columns=["Metode", f"IDH Mutan ({n.loc['mutant'].sum()} Pasien)",
                                 f"IDH Wildtype ({n.loc['wildtype'].sum()} Pasien)"])


def tabel_4_13(backbone=MAIN) -> pd.DataFrame:
    """Kesalahan Prediksi Selective Expert Execution menurut Derajat dan Status IDH (kondisi lengkap, ambang 0,5).
    Jumlah salah = pasien kelas tersebut × (1 − recall kelas tersebut) dari subgroup_full.csv."""
    full, n = _subgroup(backbone)
    rows = []
    for y, derajat in ((0, "Derajat 2–3"), (1, "Derajat 4")):
        for idh, nama in (("mutant", "IDH mutan"), ("wildtype", "IDH wildtype")):
            total = int(n.loc[idh, y])
            salah = int(round(total * (1 - full.loc[(idh, "proposed_top_p"), f"recall_{y}"])))
            rows.append([f"{derajat}, {nama}", total, salah])
    rows.append(["Seluruh pasien", sum(r[1] for r in rows), sum(r[2] for r in rows)])
    return pd.DataFrame([[k, str(t), str(s), koma(100 * s / t, 1) + "%"] for k, t, s in rows],
                        columns=["Kelompok", "Pasien", "Salah Prediksi", "Persentase"])


TABEL = {f"4.{i}": globals()[f"tabel_4_{i}"] for i in range(1, 14)}


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    for k, fn in TABEL.items():
        print(f"\nTabel {k}  {fn.__doc__.splitlines()[0]}")
        print(fn().to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
