"""Notebook 13-14: final model (seluruh pasien) dan pemeriksaan train/val/test (arahan pembimbing)."""
from nb_common import C, M, SETUP, SETUP_MD, params

NB13 = [
    M(r'''
        # 13 · Final model
        Nested CV menilai **prosedur** pemilihan: prosedur yang sama dijalankan di kelima outer fold, dan setiap
        pasien diuji tepat sekali oleh model yang tidak pernah melihatnya. Hasilnya adalah perkiraan performa.
        Model yang akan dipakai (**final model**) dibuat dengan menjalankan prosedur yang **sama persis** satu kali
        lagi pada **seluruh 495 pasien**:

        1. **Tahap 2.** Kurva 5-fold CV di seluruh pasien → jumlah epoch tiap modalitas → expert dilatih ulang di
           seluruh pasien. Gerbang matriks spesialisasi dari prediksi out-of-fold.
        2. **Target kegunaan** cross-fit untuk setiap run.
        3. **TPE** 3 konfigurasi × 40 trial pada 5-fold CV seluruh pasien (hyperparameter dan epoch).
        4. **Tahap 3.** Seluruh metode; konfigurasi entropy atau curriculum dipilih dari L_cv terendah.
        5. **Aturan keputusan.** Nilai Top-p, Top-k, threshold dari prediksi out-of-fold 5-fold CV.

        Hyperparameter kelima outer fold **tidak dipakai langsung**; semuanya hanya hasil pengujian prosedur.
        Final model **tidak punya pasien uji**; performanya dilaporkan dari nested CV (notebook 09).
        Waktu: sekitar 45–60 menit, terutama TPE. Bagian yang sudah ada dilewati bila sel dijalankan ulang.
    '''),
    SETUP_MD, SETUP, params(),
    C(r'''
        from src.config import FULL
        from src.data.datasets import FeatureBank
        from src.data.splits import load_splits, require_final_splits
        from src.train import final_model as fm

        splits = load_splits()
        require_final_splits(splits)
        ylut = dict(zip(*[pd.read_csv(paths.manifest_csv()).query("complete == 1")[k] for k in ("pid", "y")]))
        md(f"Final model: **{len(splits['full']['dev'])} pasien** "
           f"({sum(ylut[p] == 0 for p in splits['full']['dev'])} kelas 0). Fold pemilihan (eval): "
           + ", ".join(f"{len(g['eval'])}" for g in splits["full"]["inner"]))
        bank = FeatureBank(BACKBONE, device)
    '''),
    M(r'''
        ## 1 · Tahap 2: expert
    '''),
    C(r'''
        spec = fm.step_stage2(bank, splits, BACKBONE)
        E = load_json(paths.stage2_epochs_json(BACKBONE, FULL))["modalities"]
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
        for i, m in enumerate(MODALITIES):
            e = E[m]
            axes[0].plot(e["smoothed"], color=viz.PALETTE[i], linewidth=2, label=f"{m}: {e['epochs']} epoch")
            axes[0].scatter([e["index"]], [e["value"]], s=60, color=viz.PALETTE[i], edgecolor=viz.SURFACE, zorder=5)
        axes[0].set_xlabel("epoch"); axes[0].set_ylabel("WCE 5-fold CV (dihaluskan)"); axes[0].legend(fontsize=8)
        viz.heatmap(axes[1], np.array(spec["auc_matrix"]), [f"in {m}" for m in MODALITIES],
                    [f"expert {m}" for m in MODALITIES], f"spesialisasi: {'LULUS' if spec['passed'] else 'GAGAL'}",
                    bold_diag=True, vmin=0.5, vmax=1.0)
        plt.tight_layout(); save_show(fig, "final_stage2_epochs_specialization", BACKBONE)
    '''),
    M(r'''
        ## 2–3 · Target kegunaan dan TPE
        Langkah terlama. Bila terputus, jalankan ulang sel ini; study tersimpan di `outputs/tuning/{backbone}/full/`.
    '''),
    C(r'''
        fm.step_usefulness(bank, splits, BACKBONE)
        fm.step_tpe(bank, splits, BACKBONE)
    '''),
    M(r'''
        ## 4–5 · Tahap 3 dan nilai aturan keputusan
    '''),
    C(r'''
        fm.step_stage3(bank, splits, BACKBONE)
        op = fm.step_rules(BACKBONE)
    '''),
    M(r'''
        ## 6 · Ringkasan final model dan kestabilan pemilihan
        Satu baris per outer fold (hasil pengujian prosedur) dan satu baris final model. Pilihan yang berbeda antar
        baris wajar karena datanya berbeda; yang dinilai adalah apakah performanya stabil (notebook 09).
    '''),
    C(r'''
        final = fm.step_summary(BACKBONE)
        tab = fm.stability_table(BACKBONE)
        display(tab.T)
        md(f"**Final model:** konfigurasi `{final['selected']}`, nilai operasional {final['operating_points']}, "
           f"SD bobot router {final['router_adaptivity']['sd_within']:.3f}. Checkpoint metode yang diusulkan: "
           f"`{final['checkpoints'][final['selected']]}`. Perkiraan performa = nested CV 495 pasien (notebook 09).")
    '''),
    M(r'''
        ## 7 · Kurva training (untuk naskah)
        **Tahap 2.** Kurva WCE train dan validasi 5-fold CV tiap expert sampai `max_epochs`. Kurva validasi adalah
        dasar pemilihan epoch (garis merah). WCE train tidak direkam saat pemilihan, jadi run inner diulang dari
        feature cache dengan seed yang sama (sekitar setengah menit, checkpoint tidak disentuh); kode memeriksa
        bahwa kurva validasi hasil ulang sama dengan yang tersimpan.

        **Tahap 3.** Kurva L_val inner CV yang dipakai memilih epoch (putus-putus, sampai 60 epoch), serta loss
        train dan L_val run cv dan loss train run final sampai epoch terpilih. Loss train Tahap 3 dihitung pada
        pola ketersediaan acak dan memuat suku regularisasi (entropi; kegunaan dikali λ, sehingga pada curriculum
        nilainya jauh di atas L_val), sedangkan L_val adalah WCE rata-rata 15 pola. Yang dibaca adalah bentuk
        kurvanya, bukan selisih nilainya.
    '''),
    C(r'''
        from src.eval import training_curves as tcv

        tcv.main(["--backbone", BACKBONE, "--outer", "full"])
        d2 = tcv.stage2_curves(BACKBONE, FULL)
        md("Selisih maksimum kurva validasi hasil ulang terhadap `epochs.json`: "
           + ", ".join(f"{m} {d2['modalities'][m]['max_abs_diff_vs_stored']:.1e}" for m in MODALITIES))
        show_png(paths.figures_dir(BACKBONE) / "training_curves_stage2_full.png", width=1300)
        show_png(paths.figures_dir(BACKBONE) / "training_curves_stage3_full.png", width=1300)
    '''),
]

NB14 = [
    M(r'''
        # 14 · Pemeriksaan train/val/test (pendukung)
        Arahan pembimbing: satu split train/val/test di awal (64/16/20, stratified), lalu konfigurasi terbaik setiap
        outer fold dilatih di train dan dibandingkan.

        1. **Kandidat** = konfigurasi kelima outer fold nested CV (epoch Tahap 2, konfigurasi dan hyperparameter
           Tahap 3, epoch, nilai aturan keputusan). Setiap metode punya lima kandidat.
        2. Setiap kandidat dilatih di **train** (316 pasien).
        3. Setiap metode memilih kandidat terbaiknya di **validation set** (80 pasien) berdasarkan L_val
           (`holdout_check.selection` di `configs/base.yaml`). **Test belum disentuh.**
        4. Kandidat terpilih setiap metode diuji **satu kali** di **test set** (99 pasien).

        **Cara membaca hasilnya.** Hasil utama tetap nested CV 495 pasien. Pemeriksaan ini pendukung karena
        (a) test set hanya 99 pasien (20 kelas 0), sehingga confidence interval lebar; (b) hyperparameter kandidat
        dipilih di nested CV yang datanya mencakup pasien test ini; (c) prediksi seluruh pasien sudah dilihat di
        nested CV. Pemilihan dilakukan di validation set, bukan di test set, supaya angka test tidak terlalu optimis.
    '''),
    SETUP_MD, SETUP, params(),
    C(r'''
        from src.data.splits import load_splits, require_final_splits
        from src.eval import holdout_check as hc

        splits = load_splits(); require_final_splits(splits)
        h = splits["holdout"]
        ylut = dict(zip(*[pd.read_csv(paths.manifest_csv()).query("complete == 1")[k] for k in ("pid", "y")]))
        display(pd.DataFrame({k: {"pasien": len(h[k]), "kelas 0": sum(ylut[p] == 0 for p in h[k])}
                              for k in ("train", "val", "test")}))
        show_source(hc.candidate_settings, hc.choose)
    '''),
    M(r'''
        ## Training kandidat, pemilihan di validation set, lalu satu kali evaluasi test
    '''),
    C(r'''
        out = hc.run(BACKBONE)
        sc = out["scores"]
        key = "L_val" if CFG["holdout_check"]["selection"] == "loss" else "auc_full"
        md(f"### Validation set: {key} setiap kandidat (kandidat = outer fold asal konfigurasi)")
        display(sc.pivot_table(index="method", columns="candidate", values=key).round(4))
        display(sc.pivot_table(index="method", columns="candidate", values="auc_full").round(3)
                  .rename_axis("AUC val kondisi lengkap"))
        md("**Kandidat terpilih:** " + ", ".join(f"{viz.METHOD_LABEL.get(k, k)} = {v}" for k, v in out["picked"].items()))
    '''),
    M(r'''
        ## Test set (99 pasien)
    '''),
    C(r'''
        cols = ["label", "auc", "auc_low", "auc_high", "macro_f1", "balanced_accuracy", "mean_experts"]
        for name, t in (("kondisi lengkap", out["full"]), ("rata-rata 15 pola", out["mean15"])):
            md(f"### {name}")
            t = t.set_index("label")[cols[1:]]
            display(t.loc[[l for l in viz.order_labels(t.index)]].round(3))
        b = out["bootstrap"]
        md("### Non-inferiority (margin 0,05), Top-p")
        display(b[b["rule"] == "top_p"][["comparator", "condition", "delta_auc", "ci_low", "ci_high", "non_inferior"]]
                .round(4))
    '''),
    M(r'''
        ## Dibandingkan dengan nested CV (495 pasien)
    '''),
    C(r'''
        nested = pd.read_csv(paths.results_dir(BACKBONE, "test") / "performance_full.csv").set_index("label")
        hold = out["full"].set_index("label")
        labels = [l for l in viz.order_labels(hold.index) if l in nested.index]
        both = pd.DataFrame({"AUC nested CV (495)": nested.loc[labels, "auc"],
                             "AUC holdout test (99)": hold.loc[labels, "auc"],
                             "CI 95% holdout": [f"{hold.loc[l, 'auc_low']:.3f}–{hold.loc[l, 'auc_high']:.3f}"
                                                for l in labels]})
        display(both.round(3))
        inside = all(hold.loc[l, "auc_low"] <= nested.loc[l, "auc"] <= hold.loc[l, "auc_high"] for l in labels)
        md("AUC nested CV setiap metode berada di dalam CI 95% holdout, jadi kedua evaluasi konsisten." if inside else
           "Ada metode yang AUC nested CV-nya di luar CI 95% holdout; periksa metode tersebut.")
    '''),
]

NOTEBOOKS = {
    "13_final_model.ipynb": NB13,
    "14_holdout_check.ipynb": NB14,
}
