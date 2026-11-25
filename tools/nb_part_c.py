"""Notebook 09-12: evaluasi pada pasien uji outer fold, diagnostik router, biaya komputasi, sensitivity analysis."""
from nb_common import C, M, SETUP, SETUP_MD, params

NB09 = [
    M(r'''
        # 09 · Evaluasi pada pasien uji (kelima outer fold)
        **technical.md §13, §15.** Model refit tiap outer fold memprediksi pasien uji outer fold itu, dengan
        konfigurasi dan nilai operasional yang dipilih dari inner CV outer fold yang sama. Prediksi kelima outer fold
        digabung: **seluruh 495 pasien (99 kelas 0), masing-masing dinilai tepat sekali oleh model yang tidak pernah
        melihatnya.** Satu seed: metrik sebagai nilai titik, AUC disertai **IK 95% bootstrap** (pasien sebagai unit).
        Rincian per outer fold menunjukkan variasi antar-model.

        Setiap metode dievaluasi pada **15 pola ketersediaan**. Metrik: AUC (utama), precision dan recall per kelas,
        macro F1, balanced accuracy (ambang 0,5).
    '''),
    SETUP_MD, SETUP, params(),
    M(r'''
        ## Prediksi pasien uji dan tabel performa
        Prediksi dibuat sekali; kalau berkasnya sudah ada, langkah ini dilewati. Kode menolak membuatnya bila nilai
        operasional salah satu outer fold belum ada.
    '''),
    C(r'''
        from src.eval import bootstrap as bs, figures as fg, patterns as pt, predict as pr

        if paths.predictions_file(BACKBONE, "test", "proposed").exists():
            print("prediksi pasien uji sudah ada, dilewati")
        else:
            pr.main(["--backbone", BACKBONE, "--set", "test"])
        pt.main(["--backbone", BACKBONE])
        RES = paths.results_dir(BACKBONE, "test")
    '''),
    C(r'''
        METRICS = ["auc", "macro_f1", "balanced_accuracy", "recall_0", "recall_1", "mean_experts"]

        def ordered(df):
            return df.set_index("label").loc[viz.order_labels(df["label"])].reset_index()

        tabs = {k: ordered(pd.read_csv(RES / f"performance_{k}.csv")) for k in ("full", "mean15")}
        md("### Kondisi lengkap (keempat modalitas)")
        display(ci_table(tabs["full"], METRICS))
        md("### Rata-rata 15 pola (Single-Modality: 8 pola yang memuat T1c)")
        display(ci_table(tabs["mean15"], METRICS))
        md("### AUC kondisi lengkap per outer fold")
        bo = pd.read_csv(RES / "performance_full_by_outer.csv")
        piv = bo.pivot_table(index="label", columns="outer", values="auc")
        piv = piv.loc[viz.order_labels(piv.index)]
        piv.index = [viz.METHOD_LABEL.get(l, l) for l in piv.index]
        display(piv.assign(**{"rata-rata": piv.mean(1), "SD": piv.std(1)}).round(3))
    '''),
    M(r'''
        ## Performa terhadap biaya
        Sumbu x = rata-rata jumlah expert yang dijalankan; garis vertikal = IK 95% AUC.
    '''),
    C(r'''
        MAIN = viz.METHOD_ORDER[:8]
        fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
        for ax, (title, d) in zip(axes, [("keempat modalitas tersedia", tabs["full"]),
                                         ("rata-rata 15 pola", tabs["mean15"])]):
            for _, r in d[d["label"].isin(MAIN)].iterrows():
                ax.errorbar(r["mean_experts"], r["auc"], yerr=[[r["auc"] - r["auc_low"]], [r["auc_high"] - r["auc"]]],
                            fmt="o", markersize=9, capsize=3, color=viz.METHOD_COLOR[r["label"]],
                            label=viz.METHOD_LABEL[r["label"]])
            ax.set_title(title); ax.set_xlabel("rata-rata jumlah expert dijalankan")
        axes[0].set_ylabel("AUC [IK 95%]")
        axes[1].legend(fontsize=8, loc="lower right")
        plt.tight_layout(); save_show(fig, "performance_vs_experts", BACKBONE)
    '''),
    M(r'''
        ## AUC per pola ketersediaan
    '''),
    C(r'''
        bp = pd.read_csv(RES / "performance_by_pattern.csv", dtype={"pattern": str})
        labels = [l for l in viz.order_labels(bp["label"]) if l in MAIN]
        pats = sorted(bp["pattern"].unique(), key=lambda p: (-p.count("1"), p))
        A = bp.pivot_table(index="pattern", columns="label", values="auc").reindex(index=pats, columns=labels)
        fig, ax = plt.subplots(figsize=(14, 8))
        im = viz.heatmap(ax, A.to_numpy(), [viz.METHOD_LABEL[l] for l in labels], [viz.pattern_label(p) for p in pats],
                         "AUC per pola (kosong = metode tidak berlaku)", vmin=0.5, vmax=1.0)
        fig.colorbar(im, ax=ax, label="AUC")
        plt.tight_layout(); save_show(fig, "auc_by_pattern", BACKBONE)
    '''),
    M(r'''
        ## Kurva aturan keputusan: inner CV (dasar pemilihan) dan pasien uji
        Kurva pasien uji memakai grid nilai yang sama untuk kelima outer fold; titik besar adalah hasil nilai
        operasional yang benar-benar dipakai. Titik itu tidak harus berada di kurva, karena setiap outer fold
        memakai nilai operasionalnya sendiri.
    '''),
    C(r'''
        fg.main(["--backbone", BACKBONE])
        show_png(paths.figures_dir(BACKBONE) / "curve_cv.png", width=1300)
        show_png(paths.figures_dir(BACKBONE) / "curve_test.png", width=1100)
    '''),
    M(r'''
        ## Uji non-inferiority (bootstrap 10.000 resample pasien)
        Selisih AUC = metode yang diusulkan − pembanding, pada 495 pasien uji. **Non-inferior** jika batas bawah IK 95%
        > −0,05. Uji utama: Top-p, kondisi lengkap.
    '''),
    C(r'''
        bs.main(["--backbone", BACKBONE])
        boot = pd.read_csv(RES / "bootstrap.csv")
        boot = boot.sort_values(["condition", "rule", "comparator"], ascending=[False, True, True]).reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(11, 0.32 * len(boot) + 1.5))
        ylab = []
        for i, r in boot.iterrows():
            col = viz.RULE_COLOR[r["rule"]]
            ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=col, linewidth=2)
            ax.scatter([r["delta_auc"]], [i], s=55, zorder=5, linewidth=2, edgecolor=col,
                       color=col if r["non_inferior"] else viz.SURFACE)
            cond = "lengkap" if r["condition"] == "full" else "15 pola"
            ylab.append(f"{viz.RULE_LABEL[r['rule']]} vs {viz.METHOD_LABEL[r['comparator']]} · {cond}")
        ax.set_yticks(range(len(boot)), ylab, fontsize=7); ax.invert_yaxis()
        ax.axvline(0, color=viz.INK2, linewidth=1)
        ax.axvline(-CFG["eval"]["ni_margin"], color=viz.PALETTE[7], linestyle="--", linewidth=1)
        ax.set_xlabel("selisih AUC dan IK 95%  (titik penuh = non-inferior; garis merah = −0,05)")
        ax.grid(axis="y", visible=False)
        plt.tight_layout(); save_show(fig, "noninferiority", BACKBONE)
        boot[["rule", "comparator", "condition", "role", "delta_auc", "ci_low", "ci_high", "non_inferior"]]
    '''),
    M(r'''
        ## Non-inferiority per pola ketersediaan (pendukung)
        RQ1 menanyakan performa **ketika sebagian modalitas tidak tersedia**. Uji utama di atas hanya kondisi
        lengkap dan rata-rata 15 pola. Di sini selisih AUC berpasangan Top-p − pembanding dihitung pada setiap pola,
        serta rata-rata 7 pola **tanpa T1c** (modalitas terkuat hilang) dan 8 pola dengan T1c, dengan resample
        pasien yang sama. Ada 45 perbandingan per pola tanpa koreksi perbandingan berganda, jadi yang dibaca adalah
        polanya secara keseluruhan: berapa pola yang batas bawah IK-nya melewati −0,05, dan berapa yang IK-nya
        seluruhnya di bawah 0 (lebih rendah secara signifikan tetapi masih dalam margin).
    '''),
    C(r'''
        bpat = pd.read_csv(RES / "bootstrap_by_pattern.csv", dtype={"pattern": str})
        grp = bpat[bpat["condition"] != "pattern"].copy()
        grp["kelompok"] = grp["condition"].map({"no_t1c": "7 pola tanpa T1c", "with_t1c": "8 pola dengan T1c"})
        grp["pembanding"] = grp["comparator"].map(viz.METHOD_LABEL)
        display(grp.set_index(["kelompok", "pembanding"])[["auc_proposed", "auc_comparator", "delta_auc", "ci_low",
                                                            "ci_high", "non_inferior"]].round(3))

        per = bpat[bpat["condition"] == "pattern"].copy()
        pats = sorted(per["pattern"].unique(), key=lambda p: (p[MODALITIES.index("T1c")] == "1", -p.count("1"), p))
        comps = list(per["comparator"].unique())
        fig, ax = plt.subplots(figsize=(10, 0.42 * len(pats) + 1.6))
        for j, m in enumerate(comps):
            d = per[per["comparator"] == m].set_index("pattern").loc[pats]
            yy = np.arange(len(pats)) + (j - 1) * 0.25
            col = viz.METHOD_COLOR[m]
            ax.hlines(yy, d["ci_low"], d["ci_high"], color=col, linewidth=2)
            ax.scatter(d["delta_auc"], yy, s=30, color=col, zorder=5, label=f"vs {viz.METHOD_LABEL[m]}")
        n_no = sum(p[MODALITIES.index("T1c")] == "0" for p in pats)
        ax.axhline(n_no - 0.5, color=viz.INK2, linewidth=1)
        ax.set_yticks(range(len(pats)), [viz.pattern_label(p) for p in pats], fontsize=8); ax.invert_yaxis()
        ax.axvline(0, color=viz.INK2, linewidth=1)
        ax.axvline(-CFG["eval"]["ni_margin"], color=viz.PALETTE[7], linestyle="--", linewidth=1)
        ax.set_xlabel("selisih AUC Top-p − pembanding dan IK 95%  (garis merah = −0,05)")
        ax.set_title(f"per pola: {n_no} pola teratas tanpa T1c"); ax.legend(fontsize=8, loc="lower left")
        ax.grid(axis="y", visible=False)
        plt.tight_layout(); save_show(fig, "noninferiority_by_pattern", BACKBONE)
        md(f"Pola yang batas bawah IK-nya ≤ −0,05: **{int((~per['non_inferior']).sum())} dari {len(per)}**. "
           f"Pola dengan IK seluruhnya di bawah 0: **{int(per['ci_below_zero'].sum())}** "
           f"({', '.join(f'{viz.pattern_label(p)} vs {viz.METHOD_LABEL[m]}' for p, m in per.loc[per['ci_below_zero'], ['pattern', 'comparator']].itertuples(index=False)) or 'tidak ada'}).")
    '''),
    M(r'''
        ## Performa tiap expert (RQ2)
        AUC expert Tahap 2 (model refit) pada modalitasnya sendiri, 495 pasien uji.
    '''),
    C(r'''
        ea = pd.read_csv(RES / "expert_auc.csv")
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.bar(ea["expert"], ea["auc"], yerr=[ea["auc"] - ea["auc_low"], ea["auc_high"] - ea["auc"]], capsize=4,
               edgecolor=viz.SURFACE, linewidth=2, color=[viz.MOD_COLOR[m] for m in ea["expert"]])
        for x, v in zip(ea["expert"], ea["auc"]):
            ax.annotate(f"{v:.3f}", (x, v), ha="center", va="bottom", xytext=(0, 8), textcoords="offset points", fontsize=9)
        ax.set_ylim(0.5, 1.0); ax.set_ylabel("AUC [IK 95%]"); ax.grid(axis="x", visible=False)
        plt.tight_layout(); save_show(fig, "expert_auc", BACKBONE)
    '''),
]

NB10 = [
    M(r'''
        # 10 · Diagnostik router, subgroup IDH, dan analisis kualitatif
        **technical.md §16–§17** (diagnostik untuk RQ1), pada 495 pasien uji kelima outer fold.

        | Diagnostik | Arti |
        |---|---|
        | `H̄ / ln 4` | rata-rata entropy bobot **tiap pasien**; rendah = tiap pasien memusatkan bobot pada sedikit modalitas |
        | `H(w̄) / ln 4` | entropy dari **rata-rata** bobot; rendah = semua pasien memusat ke modalitas yang sama (**collapse**) |
        | SD `w_i` | variasi bobot antarpasien; nol = router tidak adaptif |
        | Spearman(`w_i`, margin_i) | apakah bobot besar diberikan pada expert yang memang benar untuk pasien itu (pasca-hoc) |
        | per outer fold | modalitas yang paling sering dipilih router model refit; 100% = satu modalitas untuk semua pasien |
    '''),
    SETUP_MD, SETUP, params(),
    C(r'''
        from src.eval import diagnostics as dg, qualitative as ql, subgroup as sg
        from src.eval.metrics import load_predictions

        SET = "test"
        dg.main(["--backbone", BACKBONE])
        res = paths.results_dir(BACKBONE, SET)
        diag = pd.read_csv(res / "diagnostics_full.csv")
        cols = (["method", "H_bar_norm", "H_wbar_norm"] + [f"sd_w_{m}" for m in MODALITIES]
                + [f"spearman_w_margin_{m}" for m in MODALITIES])
        display(diag[cols].set_index("method"))
        md("### Router model refit per outer fold (metode yang diusulkan, kondisi lengkap)")
        pd.read_csv(res / "diagnostics_by_outer.csv").set_index("outer")
    '''),
    M(r'''
        ## Sebaran bobot routing (keempat modalitas tersedia)
    '''),
    C(r'''
        names = ["proposed_entropy", "proposed_curriculum", "post_expert_gating", "static_weight_gating"]
        fig, axes = plt.subplots(1, len(names), figsize=(18, 4.2), sharey=True)
        for ax, name in zip(axes, names):
            d = load_predictions(BACKBONE, SET, name).query("rule == 'none' and pattern == '1111'")
            bp = ax.boxplot([d[f"w_{m}"] for m in MODALITIES], tick_labels=list(MODALITIES), patch_artist=True, widths=0.6)
            for patch, mo in zip(bp["boxes"], MODALITIES):
                patch.set_facecolor(viz.MOD_COLOR[mo]); patch.set_alpha(0.6)
            ax.set_title(viz.METHOD_LABEL[name])
        axes[0].set_ylabel("bobot w")
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ## Rata-rata bobot per pola ketersediaan (metode yang diusulkan)
        Sel kosong = modalitas tidak tersedia (bobotnya tepat 0 karena availability masking).
    '''),
    C(r'''
        bpd = pd.read_csv(res / "diagnostics_by_pattern.csv", dtype={"pattern": str})
        d = bpd[bpd["method"] == "proposed"].set_index("pattern")
        pats = sorted(d.index, key=lambda p: (-p.count("1"), p))
        A = d.loc[pats, [f"mean_w_{m}" for m in MODALITIES]].to_numpy()
        A[np.array([[ch == "0" for ch in p] for p in pats])] = np.nan
        fig, ax = plt.subplots(figsize=(8, 8))
        viz.heatmap(ax, A, list(MODALITIES), [viz.pattern_label(p) for p in pats], "rata-rata w", fmt="{:.2f}",
                    vmin=0, vmax=1)
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ## Berapa expert yang dijalankan? (nilai operasional)
    '''),
    C(r'''
        hist = pd.read_csv(res / "expert_count_hist.csv")
        fig, axes = plt.subplots(1, 2, figsize=(15, 3.4), sharey=True)
        for ax, cond, title in zip(axes, ["full", "all_patterns"], ["keempat modalitas tersedia", "seluruh 15 pola"]):
            d = hist[hist["condition"] == cond].set_index("rule").loc[list(viz.RULE_COLOR)]
            left = np.zeros(len(d))
            for k in range(1, 5):
                v = d[f"frac_{k}"].to_numpy()
                ax.barh([viz.RULE_LABEL[r] for r in d.index], v, left=left, color=viz.COUNT_COLORS[k - 1],
                        edgecolor=viz.SURFACE, linewidth=2, label=f"{k} expert")
                for y_, (l_, v_) in enumerate(zip(left, v)):
                    if v_ > 0.06:
                        ax.text(l_ + v_ / 2, y_, f"{v_:.0%}", ha="center", va="center", fontsize=8,
                                color="white" if k >= 3 else viz.INK)
                left += v
            ax.set_xlim(0, 1); ax.set_title(title); ax.grid(axis="y", visible=False)
        axes[1].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15))
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ## Subgroup IDH
        Metrik dihitung terpisah per subgroup; kedua subgroup **tidak** dibandingkan langsung (komposisi kelas berbeda).
        AUC di dalam subgroup yang jauh lebih rendah menandakan sebagian besar kemampuan diskriminasi mengikuti
        status IDH.
    '''),
    C(r'''
        sg.main(["--backbone", BACKBONE])
        display(pd.read_csv(res / "subgroup_counts.csv"))
        sub = pd.read_csv(res / "subgroup_full.csv")
        piv = sub.pivot_table(index="label", columns="idh", values="auc")
        piv = piv.loc[[l for l in viz.order_labels(piv.index) if l in viz.METHOD_ORDER[:8]]]
        fig, ax = plt.subplots(figsize=(12, 4))
        x = np.arange(len(piv))
        for j, (g, col) in enumerate(zip(piv.columns, [viz.PALETTE[1], viz.PALETTE[0]])):
            ax.bar(x + (j - 0.5) * 0.38, piv[g], width=0.38, color=col, edgecolor=viz.SURFACE, linewidth=2, label=f"IDH {g}")
        ax.set_xticks(x, [viz.METHOD_LABEL[l] for l in piv.index], rotation=25, ha="right")
        ax.set_ylim(0.5, 1.0); ax.set_ylabel("AUC (keempat modalitas)"); ax.legend(); ax.grid(axis="x", visible=False)
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ## Analisis kualitatif
        Kriteria ditetapkan sebelum hasil: (1) selisih probabilitas terbesar antara metode yang diusulkan (Top-p)
        dan Post-Expert Gating; (2) 5% prediksi terburuk metode yang diusulkan.
    '''),
    C(r'''
        ql.main(["--backbone", BACKBONE, "--figures"])
        display(pd.read_csv(res / "qualitative_disagreement.csv", index_col=0).head(10))
        qdir = paths.figures_dir(BACKBONE) / f"qualitative_{SET}"
        for p in sorted(qdir.glob("disagreement_*.png"))[:3] + sorted(qdir.glob("worst_*.png"))[:3]:
            show_png(p, width=900)
    '''),
    M(r'''
        ## Apakah kesalahan berasal dari slice yang tidak melihat tumor?
        Notebook 02 dan 01b: dengan 28 anchor × jarak 3, 3 pasien lesinya dan 4 pasien core-nya sama sekali
        tidak terlihat. Di bawah: posisi pasien-pasien ini di antara seluruh prediksi, diurutkan dari probabilitas kelas
        sebenarnya terendah. Penanda ini pasca-hoc dan tidak pernah dipakai model.
    '''),
    C(r'''
        ns_path = res / "qualitative_tumor_not_seen.csv"
        if not ns_path.exists():
            md("*Cek cakupan tumor (notebook 02) belum dijalankan.*")
        else:
            ns = pd.read_csv(ns_path, index_col=0)
            display(ns)
            worst_all = pd.read_csv(res / "qualitative_worst.csv", index_col=0)
            prop = load_predictions(BACKBONE, SET, "proposed").query("rule == 'top_p' and pattern == '1111'")
            pt_ = prop.assign(p_true=np.where(prop["y"] == 1, prop["prob1"], 1 - prop["prob1"])) \
                      .set_index("pid")["p_true"].sort_values()
            x = np.arange(1, len(pt_) + 1)
            fig, ax = plt.subplots(figsize=(15, 4.4))
            ax.scatter(x, pt_.to_numpy(), s=10, color=viz.LIGHT, label="semua pasien")
            ax.axvspan(0.5, len(worst_all) + 0.5, color=viz.PALETTE[7], alpha=0.08, linewidth=0)
            ax.text(len(worst_all) / 2, 1.02, "5% terburuk", ha="center", fontsize=8, color=viz.PALETTE[7])
            for flag, col, mk, lab in [("core_not_seen", viz.PALETTE[1], "o", "core tidak terlihat"),
                                       ("lesion_not_seen", viz.INK, "X", "lesi tidak terlihat")]:
                sel = ns[ns[flag] == True]  # noqa: E712
                ax.scatter(sel["rank_worst"], sel["p_true"], s=70, marker=mk, color=col, edgecolor=viz.SURFACE,
                           linewidth=1, zorder=5, label=lab)
                for pid, r in sel.iterrows():
                    ax.annotate(pid.replace("UCSF-PDGM-", ""), (r["rank_worst"], r["p_true"]), xytext=(4, 6),
                                textcoords="offset points", fontsize=7)
            ax.set_xlabel("peringkat pasien (1 = prediksi paling salah)"); ax.set_ylabel("p(kelas sebenarnya)")
            ax.set_ylim(0, 1.06); ax.legend(loc="lower right")
            plt.tight_layout(); plt.show()
            md(f"**{int(ns['in_worst'].sum())} dari {len(ns)}** pasien dengan tumor tidak terlihat masuk "
               f"{len(worst_all)} prediksi terburuk.")
    '''),
]

NB11 = [
    M(r'''
        # 11 · Biaya komputasi
        **technical.md §14.** Diukur dengan **wall-clock time** pada jalur citra → prediksi, tanpa feature cache:

        ```
        citra 2.5D di RAM (CPU)
          → pindahkan anchor router ke GPU → router → aturan keputusan      (selalu dihitung)
          → untuk tiap expert TERPILIH saja: pindahkan 28 anchor slice → backbone → rata-rata → adapter
          → fusion → probabilitas kembali ke CPU → torch.cuda.synchronize()
        ```

        Expert yang tidak terpilih melewati seluruh jalurnya, termasuk pemindahan data ke GPU. Yang diukur adalah
        **final model** (notebook 13, `cost.outer: full`) dengan nilai operasional final model. Citra input: 99 pasien
        uji outer fold `cost.image_outer` (default 0). Arsitektur sama untuk semua pasien, jadi biaya per pasien hanya
        bergantung pada jumlah expert yang dijalankan; pengukuran ini hanya untuk biaya, bukan performa. bf16 autocast
        untuk semua metode. Latency batch 1: 20 iterasi warmup dibuang, 100 diukur, median dan IQR.
    '''),
    SETUP_MD, SETUP, params(),
    C(r'''
        from src.cost import flops as fl, latency as lt
        from src.inference.end_to_end import EndToEnd

        show_source(EndToEnd.__call__)
    '''),
    M(r'''
        ## Pengukuran
        Karena masalahnya adalah modalitas yang hilang, biaya diukur di **ke-15 pola** (`PATTERN_MODE = "all"`).
        Latency batch 1, throughput batch 1, overhead router, dan FLOPs diukur di setiap pola; latency batch 16
        hanya di kondisi lengkap. `PATTERN_MODE = "full"` hanya mengukur kondisi lengkap (beberapa menit).

        Dua kelompok model diukur:
        - **final model** (`full`), biaya model yang benar-benar dipakai, citra pasien uji outer fold 0;
        - **model kelima outer fold** (`0..4`), masing-masing pada **pasien ujinya sendiri** (99 pasien), jadi
          kelimanya mencakup 495 pasien yang sama dengan AUC nested CV. Ini biaya nested CV, pasangan langsung AUC
          notebook 09 untuk menjawab rumusan masalah.

        Satu model sekitar 40 menit untuk DINOv2 dan 20 menit untuk ResNet-34. Model yang hasilnya sudah ada
        dilewati; set `REMEASURE = True` untuk mengukur ulang semuanya.
    '''),
    C(r'''
        from src.config import FULL, OUTER_FOLDS
        from src.cost.common import cost_csv

        PATTERN_MODE = "all"
        REMEASURE = False
        for o in [FULL, *OUTER_FOLDS]:
            for mod, kind in ((lt, "latency"), (fl, "flops")):
                if REMEASURE or not cost_csv(BACKBONE, kind, o).exists():
                    mod.main(["--backbone", BACKBONE, "--patterns", PATTERN_MODE, "--outer", str(o)])
                else:
                    print(f"dilewati (sudah ada): {paths.rel(cost_csv(BACKBONE, kind, o))}")
        res = paths.results_dir(BACKBONE)
    '''),
    C(r'''
        BS = CFG["cost"]["batch_size"]
        lat = pd.read_csv(res / "cost_latency.csv", dtype={"pattern": str})
        f = lat[lat["pattern"] == "1111"].sort_values("batch1_median_ms", ascending=False)
        fig, axes = plt.subplots(1, 2, figsize=(17, 4.8), sharey=True)
        for ax, prefix, title in zip(axes, ["batch1", f"batch{BS}"], ["batch 1 (satu pasien)", f"batch {BS} pasien"]):
            med = f[f"{prefix}_median_ms"].to_numpy()
            err = [med - f[f"{prefix}_q1_ms"].to_numpy(), f[f"{prefix}_q3_ms"].to_numpy() - med]
            ax.barh([viz.METHOD_LABEL[l] for l in f["label"]], med, xerr=err, capsize=3, edgecolor=viz.SURFACE,
                    linewidth=2, color=[viz.METHOD_COLOR[l] for l in f["label"]])
            for y_, (m_, e_) in enumerate(zip(med, f["mean_experts"])):
                ax.text(m_, y_, f"   {m_:.1f} ms · {e_:.2f} expert", va="center", fontsize=8)
            ax.set_xlabel("latency median (ms); garis = IQR"); ax.set_title(title); ax.grid(axis="y", visible=False)
        plt.tight_layout(); save_show(fig, "cost_latency_full", BACKBONE)
        f[["label", "mean_experts", "batch1_median_ms", "router_batch1_median_ms",
           "throughput_batch1_per_s", f"throughput_batch{BS}_per_s"]].set_index("label")
    '''),
    M(r'''
        ## Latency dan FLOPs terhadap jumlah expert
        Kalau FLOPs turun tetapi wall-clock tidak, hasil itu tetap dilaporkan.
    '''),
    C(r'''
        fp = pd.read_csv(res / "cost_flops.csv", dtype={"pattern": str})
        fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
        for label, d in lat.groupby("label"):
            axes[0].scatter(d["mean_experts"], d["batch1_median_ms"], s=40, color=viz.METHOD_COLOR[label],
                            label=viz.METHOD_LABEL[label], edgecolor=viz.SURFACE, linewidth=1)
        for label, d in fp.groupby("label"):
            axes[1].scatter(d["mean_experts"], d["gflops_per_patient_mean"], s=40, color=viz.METHOD_COLOR[label],
                            edgecolor=viz.SURFACE, linewidth=1)
        axes[0].set_ylabel("latency batch 1, median (ms)"); axes[1].set_ylabel("GFLOPs per pasien")
        for ax in axes:
            ax.set_xlabel("rata-rata jumlah expert dijalankan")
        axes[0].legend(fontsize=8)
        plt.tight_layout(); save_show(fig, "cost_vs_experts", BACKBONE)
        fp[fp["pattern"] == "1111"].set_index("label")[["mean_experts", "gflops_per_patient_mean", "router_gflops",
                                                         "backbone_gflops_one_modality"]]
    '''),
    M(r'''
        ## Biaya per pola ketersediaan (final model, diukur)
        Pembanding menjalankan semua modalitas yang tersedia, jadi biayanya turun bila modalitas hilang. Metode yang
        diusulkan menjalankan expert sesuai aturan keputusan di antara modalitas yang tersedia. Penghematan relatif
        karena itu paling besar pada kondisi lengkap dan mengecil ketika modalitas yang tersedia tinggal sedikit;
        pada pola satu modalitas semua metode menjalankan satu expert. Rasio = rata-rata latency ketiga pembanding
        (concat, static, post-expert) dibagi latency metode yang diusulkan.
    '''),
    C(r'''
        if lat["pattern"].nunique() == 1:
            md("*Hanya kondisi lengkap yang diukur. Jalankan ulang sel pengukuran dengan `PATTERN_MODE = 'all'`.*")
        else:
            T1C_I = MODALITIES.index("T1c")
            pats = sorted(lat["pattern"].unique(), key=lambda p: (-p.count("1"), p[T1C_I] == "0", p))
            COMP = ["concat_fusion", "static_weight_gating", "post_expert_gating"]
            SHOW = ["proposed_top_p", "proposed_top_k", "proposed_threshold"] + COMP + ["single_modality"]
            Lm = lat.pivot_table(index="pattern", columns="label", values="batch1_median_ms").reindex(pats)
            Em = lat.pivot_table(index="pattern", columns="label", values="mean_experts").reindex(pats)
            Gm = fp.pivot_table(index="pattern", columns="label", values="gflops_per_patient_mean").reindex(pats)

            fig, axes = plt.subplots(1, 2, figsize=(17, 5), sharex=True)
            for label in [l for l in SHOW if l in Lm]:
                kw = dict(marker="o", markersize=4, linewidth=2 if label.startswith("proposed") else 1.2,
                          color=viz.METHOD_COLOR[label], label=viz.METHOD_LABEL[label])
                axes[0].plot(range(len(pats)), Lm[label], **kw)
                axes[1].plot(range(len(pats)), Gm[label], **kw)
            for ax, lab in zip(axes, ("latency batch 1, median (ms)", "GFLOPs per pasien")):
                ax.set_xticks(range(len(pats)), [viz.pattern_label(p) for p in pats], rotation=60, ha="right", fontsize=8)
                ax.set_ylabel(lab); ax.set_ylim(bottom=0)
            axes[0].legend(fontsize=8)
            fig.suptitle("Biaya final model per pola (kiri ke kanan: modalitas tersedia makin sedikit)")
            plt.tight_layout(); save_show(fig, "cost_by_pattern", BACKBONE)

            per_pat = pd.DataFrame({
                "modalitas tersedia": [p.count("1") for p in pats],
                "expert Top-p": Em["proposed_top_p"].round(2).to_numpy(),
                "Top-p (ms)": Lm["proposed_top_p"].round(1).to_numpy(),
                "pembanding (ms)": Lm[COMP].mean(1).round(1).to_numpy(),
                "rasio latency": (Lm[COMP].mean(1) / Lm["proposed_top_p"]).round(2).to_numpy(),
                "rasio GFLOPs": (Gm[COMP].mean(1) / Gm["proposed_top_p"]).round(2).to_numpy(),
            }, index=[viz.pattern_label(p) for p in pats])
            display(per_pat)
            md(f"Rata-rata 15 pola: Top-p {Lm['proposed_top_p'].mean():.1f} ms vs pembanding "
               f"{Lm[COMP].mean(1).mean():.1f} ms (rasio {Lm[COMP].mean(1).mean() / Lm['proposed_top_p'].mean():.2f}×); "
               f"GFLOPs {Gm['proposed_top_p'].mean():.0f} vs {Gm[COMP].mean(1).mean():.0f}.")
    '''),
    M(r'''
        ## Biaya per pola dari jumlah expert nested CV (perkiraan)
        Final model di atas memakai satu set nilai operasional. Nested CV (notebook 09) memakai nilai operasional
        tiap outer fold, sehingga jumlah expert per pola bisa berbeda. FLOPs per pasien hampir seluruhnya backbone,
        jadi diperkirakan dari jumlah expert: router + n × FLOPs backbone satu modalitas (dari pengukuran di atas).
        Adapter dan fusion diabaikan (kurang dari 0,01% FLOPs).
    '''),
    C(r'''
        bp = pd.read_csv(paths.results_dir(BACKBONE, "test") / "performance_by_pattern.csv", dtype={"pattern": str})
        one = float(fp["backbone_gflops_one_modality"].iloc[0])
        router = float(fp["router_gflops"].dropna().iloc[0])
        T1C_I = MODALITIES.index("T1c")
        pats = sorted(bp["pattern"].unique(), key=lambda p: (-p.count("1"), p[T1C_I] == "0", p))
        e = {r: bp[bp["label"] == f"proposed_{r}"].set_index("pattern")["mean_experts"].reindex(pats)
             for r in ("top_p", "top_k", "threshold")}
        n_av = pd.Series([p.count("1") for p in pats], index=pats)
        est = pd.DataFrame({"modalitas tersedia": n_av,
                            **{f"expert {viz.RULE_LABEL[r]}": e[r].round(2) for r in e},
                            "GFLOPs Top-p": (router + e["top_p"] * one).round(0),
                            "GFLOPs pembanding": (n_av * one).round(0),
                            "rasio Top-p": (n_av * one / (router + e["top_p"] * one)).round(2)})
        est.index = [viz.pattern_label(p) for p in pats]
        display(est)
        md(f"Rata-rata 15 pola (nested CV): Top-p {e['top_p'].mean():.2f} expert vs pembanding {n_av.mean():.2f}; "
           f"perkiraan GFLOPs {router + e['top_p'].mean() * one:.0f} vs {n_av.mean() * one:.0f} "
           f"(rasio {n_av.mean() * one / (router + e['top_p'].mean() * one):.2f}×).")
    '''),
    M(r'''
        ## Biaya nested CV (model kelima outer fold, diukur)
        Setiap model outer fold diukur pada pasien ujinya sendiri dengan nilai operasional outer fold itu, sama
        seperti prediksi nested CV di notebook 09. Angka per pola adalah rata-rata kelima outer fold (masing-masing
        99 pasien, jadi sama dengan rata-rata atas 495 pasien). Pemeriksaan: jumlah expert yang dijalankan saat
        pengukuran harus sama dengan jumlah expert di prediksi nested CV (`performance_by_pattern.csv`); selisih
        kecil mungkin karena bf16 pada pasien yang bobot router-nya tepat di batas aturan.
    '''),
    C(r'''
        miss = [o for o in OUTER_FOLDS for k in ("latency", "flops") if not cost_csv(BACKBONE, k, o).exists()]
        if miss:
            md(f"*Belum diukur untuk outer fold {sorted(set(miss))}. Jalankan sel pengukuran di atas.*")
        else:
            lo = pd.concat([pd.read_csv(cost_csv(BACKBONE, "latency", o), dtype={"pattern": str}) for o in OUTER_FOLDS])
            fo = pd.concat([pd.read_csv(cost_csv(BACKBONE, "flops", o), dtype={"pattern": str}) for o in OUTER_FOLDS])
            bp = pd.read_csv(paths.results_dir(BACKBONE, "test") / "performance_by_pattern.csv", dtype={"pattern": str})
            T1C_I = MODALITIES.index("T1c")
            pats = sorted(lo["pattern"].unique(), key=lambda p: (-p.count("1"), p[T1C_I] == "0", p))
            COMP = ["concat_fusion", "static_weight_gating", "post_expert_gating"]
            PROP = ["proposed_top_p", "proposed_top_k", "proposed_threshold"]
            Ln = lo.pivot_table(index="pattern", columns="label", values="batch1_median_ms").reindex(pats)
            Gn = fo.pivot_table(index="pattern", columns="label", values="gflops_per_patient_mean").reindex(pats)
            En = lo.pivot_table(index="pattern", columns="label", values="mean_experts").reindex(pats)

            # pemeriksaan jumlah expert terhadap prediksi nested CV
            Ep = bp.pivot_table(index="pattern", columns="label", values="mean_experts").reindex(pats)
            diff = (En[PROP] - Ep[PROP]).abs().max()
            md("Selisih maksimum jumlah expert per pola (pengukuran vs prediksi nested CV): "
               + ", ".join(f"{viz.METHOD_LABEL[l]} {diff[l]:.3f}" for l in PROP))

            # kondisi lengkap per outer fold
            f1 = lo[lo["pattern"] == "1111"]
            per_outer = f1.pivot_table(index="outer", columns="label", values="batch1_median_ms")
            ex_outer = f1.pivot_table(index="outer", columns="label", values="mean_experts")
            tab = pd.DataFrame({"expert Top-p": ex_outer["proposed_top_p"].round(2),
                                "Top-p (ms)": per_outer["proposed_top_p"].round(1),
                                "expert Top-k": ex_outer["proposed_top_k"].round(2),
                                "Top-k (ms)": per_outer["proposed_top_k"].round(1),
                                "pembanding (ms)": per_outer[COMP].mean(1).round(1),
                                "rasio Top-p": (per_outer[COMP].mean(1) / per_outer["proposed_top_p"]).round(2)})
            md("### Kondisi lengkap per outer fold (latency batch 1, median)")
            display(tab)

            # per pola, rata-rata kelima outer fold
            fig, axes = plt.subplots(1, 2, figsize=(17, 5), sharex=True)
            for label in [l for l in PROP + COMP + ["single_modality"] if l in Ln]:
                kw = dict(marker="o", markersize=4, linewidth=2 if label.startswith("proposed") else 1.2,
                          color=viz.METHOD_COLOR[label], label=viz.METHOD_LABEL[label])
                axes[0].plot(range(len(pats)), Ln[label], **kw)
                axes[1].plot(range(len(pats)), Gn[label], **kw)
            for ax, lab in zip(axes, ("latency batch 1, median (ms)", "GFLOPs per pasien")):
                ax.set_xticks(range(len(pats)), [viz.pattern_label(p) for p in pats], rotation=60, ha="right", fontsize=8)
                ax.set_ylabel(lab); ax.set_ylim(bottom=0)
            axes[0].legend(fontsize=8)
            fig.suptitle("Biaya nested CV per pola, rata-rata kelima model outer fold "
                         "(kiri ke kanan: modalitas tersedia makin sedikit)")
            plt.tight_layout(); save_show(fig, "cost_nested_by_pattern", BACKBONE)
            per_pat = pd.DataFrame({
                "modalitas tersedia": [p.count("1") for p in pats],
                "expert Top-p": En["proposed_top_p"].round(2).to_numpy(),
                "Top-p (ms)": Ln["proposed_top_p"].round(1).to_numpy(),
                "pembanding (ms)": Ln[COMP].mean(1).round(1).to_numpy(),
                "rasio latency": (Ln[COMP].mean(1) / Ln["proposed_top_p"]).round(2).to_numpy(),
                "rasio GFLOPs": (Gn[COMP].mean(1) / Gn["proposed_top_p"]).round(2).to_numpy(),
            }, index=[viz.pattern_label(p) for p in pats])
            md("### Per pola (rata-rata kelima outer fold)")
            display(per_pat)
    '''),
    M(r'''
        ## AUC dan biaya nested CV berdampingan (untuk Bab IV)
        AUC dari notebook 09 (495 pasien, prediksi nested CV) dan biaya dari pengukuran di atas (model yang sama,
        pasien yang sama). Kolom terakhir adalah biaya final model, yaitu model yang benar-benar dipakai.
    '''),
    C(r'''
        if not miss:
            perf = {k: pd.read_csv(paths.results_dir(BACKBONE, "test") / f"performance_{k}.csv").set_index("label")
                    for k in ("full", "mean15")}
            lf = pd.read_csv(cost_csv(BACKBONE, "latency", FULL), dtype={"pattern": str})
            Lf = lf.pivot_table(index="pattern", columns="label", values="batch1_median_ms")
            labels = [l for l in viz.order_labels(Ln.columns) if l in perf["full"].index and l != "pre_execution_gating"]
            pair = pd.DataFrame({
                "AUC lengkap": perf["full"].loc[labels, "auc"].round(3),
                "AUC rata-rata 15 pola": perf["mean15"].loc[labels, "auc"].round(3),
                "expert lengkap": En.loc["1111", labels].round(2),
                "ms lengkap": Ln.loc["1111", labels].round(1),
                "ms rata-rata 15 pola": Ln[labels].mean().round(1),
                "GFLOPs lengkap": Gn.loc["1111", labels].round(0),
                "GFLOPs rata-rata 15 pola": Gn[labels].mean().round(0),
                "ms lengkap, final model": Lf.loc["1111", labels].round(1),
            })
            pair.index = [viz.METHOD_LABEL[l] for l in labels]
            display(pair)
            pair.to_csv(res / "cost_nested_vs_auc.csv")
            md("Tersimpan di `cost_nested_vs_auc.csv`. Rata-rata 15 pola untuk Single-Modality (T1c) hanya atas 8 pola "
               "yang memuat T1c.")
    '''),
]

NB12 = [
    M(r'''
        # 12 · Sensitivity analysis backbone (ResNet-34 frozen)
        **technical.md §18.1.** Apakah **arah kesimpulan** tentang aturan keputusan tetap sama bila backbone diganti?
        Untuk ResNet-34: jalankan notebook 04 dan 05–11 dengan `BACKBONE = "resnet34"` (seluruh nested CV, outer fold
        dan split yang sama). Notebook ini membandingkan backbone yang hasilnya sudah ada.
    '''),
    SETUP_MD, SETUP,
    C(r'''
        from src.config import BACKBONES, OUTER_FOLDS

        avail = [b for b in BACKBONES if (paths.results_dir(b, "test") / "performance_full.csv").exists()]
        print("backbone dengan hasil:", avail)
        rows = []
        for b in BACKBONES:
            for o in OUTER_FOLDS:
                p = paths.specialization_json(b, o)
                if p.exists():
                    j = load_json(p)
                    rows.append({"backbone": b, "outer": o, "gerbang lulus": j["passed"],
                                 "rata-rata diagonal": j["diag_mean"], "rata-rata luar diagonal": j["offdiag_mean"]})
        if rows:
            md("### Matriks spesialisasi (inner CV out-of-fold)")
            display(pd.DataFrame(rows).set_index(["backbone", "outer"]))
    '''),
    C(r'''
        def perf(b, kind):
            d = pd.read_csv(paths.results_dir(b, "test") / f"performance_{kind}.csv")
            return d.set_index("label")[["auc", "mean_experts"]].add_prefix(f"{b}: ")

        for kind, title in [("full", "kondisi lengkap"), ("mean15", "rata-rata 15 pola")]:
            if avail:
                md(f"### Pasien uji, {title}: AUC dan jumlah expert")
                t = pd.concat([perf(b, kind) for b in avail], axis=1)
                display(t.loc[[l for l in viz.order_labels(t.index) if l in viz.METHOD_ORDER[:8]]])
    '''),
    C(r'''
        rows = []
        for b in avail:
            f = paths.results_dir(b, "test") / "bootstrap.csv"
            if f.exists():
                bt = pd.read_csv(f)
                for _, r in bt[(bt["rule"] == "top_p") & (bt["condition"] == "full")].iterrows():
                    rows.append({"backbone": b, "pembanding": r["comparator"], "selisih AUC": r["delta_auc"],
                                 "IK bawah": r["ci_low"], "IK atas": r["ci_high"], "non-inferior": r["non_inferior"]})
        if rows:
            md("### Non-inferiority (Top-p, kondisi lengkap)")
            display(pd.DataFrame(rows).set_index(["pembanding", "backbone"]).sort_index())
        lat = [pd.read_csv(paths.results_dir(b) / "cost_latency.csv", dtype={"pattern": str})
               .query("pattern == '1111'").set_index("label")[["mean_experts", "batch1_median_ms"]].add_prefix(f"{b}: ")
               for b in BACKBONES if (paths.results_dir(b) / "cost_latency.csv").exists()]
        if lat:
            md("### Latency batch 1 (keempat modalitas)")
            display(pd.concat(lat, axis=1))
    '''),
]

NOTEBOOKS = {
    "09_evaluation.ipynb": NB09,
    "10_router_diagnostics.ipynb": NB10,
    "11_cost.ipynb": NB11,
    "12_backbones_sensitivity.ipynb": NB12,
}
