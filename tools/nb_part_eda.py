"""Notebook 01b: EDA sebelum keputusan teknis (arahan pembimbing)."""
from nb_common import C, M, SETUP, SETUP_MD

NB01B = [
    M(r'''
        # 01b · Exploratory data analysis (EDA)
        Notebook ini menjawab pertanyaan tentang data **sebelum** keputusan teknis preprocessing dan training
        ditetapkan. Setiap bagian berisi pertanyaan, temuan dari data, dan keputusan yang didukungnya.

        | Kelompok | Pertanyaan | Keputusan yang didukung |
        |---|---|---|
        | A1 | Berapa pasien per derajat dan seberapa timpang kelasnya? | *Weighted cross-entropy*, split *stratified*, metrik selain akurasi, nested CV |
        | A2 | Berapa pasien yang dipakai dan apakah keempat modalitas selalu tersedia? | 495 pasien; modalitas hilang disimulasikan (15 pola) |
        | A3 | Bagaimana hubungan status IDH dengan derajat? | Analisis subgroup IDH dan peringatan *confounding* |
        | B4 | Apakah ukuran, *voxel spacing*, dan orientasi seragam, dan apakah modalitas sudah selaras? | Tanpa *resampling* dan registrasi; satu mask untuk keempat modalitas |
        | B5 | Seberapa sama *brain mask* antarmodalitas? | *Common mask* (irisan keempat modalitas) |
        | B6 | Bagaimana sebaran intensitas antarpasien, dan apa efek koreksi *bias field*? | Berkas `_bias`, *clip* persentil 1–99, *z-score* per pasien |
        | B7 | Berapa ukuran otak dan tumor dalam piksel setelah *resize* ke 224? | *Bounding box* bujur sangkar dengan margin 5%, ukuran 224 |
        | C8 | Di mana letak tumor terhadap slice pusat otak, dan berapa tebalnya? | Jendela slice berpusat di slice pusat otak |
        | C9 | Berapa cakupan tumor untuk berbagai jumlah dan jarak anchor, serta jika jendela digeser? | 28 anchor × jarak 3, jendela simetris |
        | C10 | Apakah slice yang dibaca router mengandung tumor? | Router membaca 6 anchor, bukan hanya slice pusat |

        **Batas penggunaan data.** Keputusan pada kelompok B dan C tidak memakai label kelas. Segmentasi tumor
        penyedia dataset hanya dipakai untuk memeriksa cakupan jendela slice dan ukuran tumor, tidak pernah menjadi
        input model. Kelompok A memakai label hanya untuk menghitung proporsi kelas dan subgroup.

        **Output:** `outputs/eda/` (dibuat oleh `src/data/eda.py`, sekitar 2 menit; dilewati bila sudah ada).
        Grafik untuk naskah disimpan sebagai PNG di `outputs/figures/eda/`.
    '''),
    SETUP_MD, SETUP,
    C(r'''
        from src.data import eda
        from src.data.splits import load_splits
        from src.losses.wce import class_weights

        eda.run(workers=6)
        P = pd.read_csv(eda.eda_dir() / "patients.csv")
        I = pd.read_csv(eda.eda_dir() / "intensity.csv")
        prof = eda.load_profiles()
        man = pd.read_csv(paths.manifest_csv()).query("complete == 1").sort_values("pid").reset_index(drop=True)
        audit = load_json(paths.audit_dir() / "audit.json")
        assert (P["error"].fillna("") == "").all(), P[P["error"].fillna("") != ""]
        P = P.merge(man[["pid", "grade", "y", "idh"]], on="pid")
        md(f"Data EDA: **{len(P)} pasien**, {len(I)} baris statistik intensitas.")
    '''),

    # ------------------------------------------------------------------ A
    M(r'''
        ## A1 · Distribusi kelas
        **Pertanyaan.** Berapa pasien per derajat, dan seberapa timpang kelas 0 (derajat 2–3) dan kelas 1
        (derajat 4)? Berapa pasien kelas 0 yang tersisa di setiap fold?
    '''),
    C(r'''
        g = man.groupby("grade").size()
        cls = man.groupby("y").size()
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
        viz.bar(axes[0], [f"derajat {k}" for k in g.index], g.values,
                color=[viz.CLASS_COLOR[0 if k < 4 else 1] for k in g.index], title="pasien per derajat")
        viz.bar(axes[1], [viz.CLASS_LABEL[k] for k in cls.index], cls.values,
                color=[viz.CLASS_COLOR[k] for k in cls.index], title="pasien per kelas")
        plt.tight_layout(); save_show(fig, "a1_class_distribution", "eda")

        w = class_weights(man["y"].values).numpy()
        splits = load_splits()
        ylut = dict(zip(man["pid"], man["y"]))
        n0 = lambda ps: sum(ylut[p] == 0 for p in ps)
        folds = pd.DataFrame({
            "pasien uji outer fold": [n0(f["test"]) for f in splits["outer"]],
            "inner eval (min–maks)": [f"{min(n0(g['eval']) for g in f['inner'])}–{max(n0(g['eval']) for g in f['inner'])}"
                                      for f in splits["outer"]]}, index=[f"outer {f['fold']}" for f in splits["outer"]])
        display(folds.rename_axis("pasien kelas 0"))
        md(f"Kelas 0 = **{cls[0]} pasien ({cls[0] / cls.sum():.1%})**, kelas 1 = {cls[1]} pasien; rasio "
           f"1 : {cls[1] / cls[0]:.1f}. Model yang selalu menebak kelas 1 sudah mendapat akurasi "
           f"{cls[1] / cls.sum():.1%}. Bobot *weighted cross-entropy* dari seluruh data: kelas 0 = {w[0]:.3f}, "
           f"kelas 1 = {w[1]:.3f}. Setiap fold uji hanya berisi sekitar {folds.iloc[:, 0].min()}–"
           f"{folds.iloc[:, 0].max()} pasien kelas 0.")
    '''),
    M(r'''
        **Keputusan.**
        1. *Weighted cross-entropy* dengan bobot dari train set setiap fold, supaya kesalahan pada kelas 0 tidak
           tenggelam oleh kelas 1.
        2. Split *stratified* di setiap tingkat, supaya setiap fold memiliki proporsi kelas yang sama.
        3. Metrik utama AUC, didampingi *balanced accuracy* dan macro F1. Akurasi tidak dipakai karena nilai
           tingginya bisa dicapai hanya dengan menebak kelas mayoritas.
        4. Pasien kelas 0 per fold sangat sedikit, sehingga satu validation set kecil membuat pemilihan tidak
           stabil. Karena itu evaluasi memakai nested CV (setiap pasien diuji tepat sekali) dan *bootstrap* untuk
           *confidence interval*.
    '''),
    M(r'''
        ## A2 · Kelengkapan data dan modalitas
        **Pertanyaan.** Berapa baris metadata yang menjadi pasien analisis, dan apakah keempat modalitas tersedia
        untuk setiap pasien?
    '''),
    C(r'''
        c2 = audit["checks"]["2_counts"]["counts"]
        c4 = audit["checks"]["4_filenames"]["missing_per_suffix"]
        flow = pd.Series({"baris metadata": c2["n_metadata_rows"], "studi follow-up (_FU), dikeluarkan": c2["n_followup_metadata"],
                          "pasien (studi utama)": c2["n_patients"],
                          "pasien dengan keempat modalitas": audit["checks"]["3_completeness"]["n_complete"]})
        display(flow.to_frame("jumlah"))
        display(pd.Series(c4).rename("berkas hilang").to_frame())
    '''),
    M(r'''
        **Keputusan.** Seluruh 495 pasien memiliki keempat modalitas, jadi tidak ada pasien yang dikeluarkan karena
        modalitas hilang. Konsekuensinya, kondisi modalitas hilang tidak terjadi secara alami pada dataset ini.
        Kondisi itu **disimulasikan** dengan menutup modalitas sesuai 15 pola ketersediaan (semua kombinasi
        minimal satu modalitas), dan evaluasi melaporkan kondisi lengkap serta rata-rata 15 pola.
    '''),
    M(r'''
        ## A3 · Status IDH dan derajat
        **Pertanyaan.** Apakah status IDH tersebar merata di kedua kelas?
    '''),
    C(r'''
        ct = pd.crosstab(man["grade"], man["idh"], margins=True, margins_name="total")
        ct["% mutant"] = (100 * ct["mutant"] / ct["total"]).round(1)
        display(ct)
        cy = pd.crosstab(man["y"], man["idh"])
        md(f"IDH mutant: **{cy.loc[0, 'mutant']} dari {cy.loc[0].sum()}** pasien kelas 0 "
           f"({cy.loc[0, 'mutant'] / cy.loc[0].sum():.0%}) dibanding {cy.loc[1, 'mutant']} dari {cy.loc[1].sum()} "
           f"pasien kelas 1 ({cy.loc[1, 'mutant'] / cy.loc[1].sum():.0%}).")
    '''),
    M(r'''
        **Keputusan.** Status IDH sangat berkaitan dengan derajat: sebagian besar derajat 2–3 adalah IDH mutant dan
        sebagian besar derajat 4 adalah IDH wildtype. Model bisa saja membedakan kelas lewat ciri citra yang khas
        IDH, bukan ciri derajat. Karena itu evaluasi menambahkan analisis subgroup per status IDH, dan hasilnya
        ditulis dengan peringatan *confounding*. Status IDH tidak dipakai sebagai input.
    '''),

    # ------------------------------------------------------------------ B
    M(r'''
        ## B4 · Geometri dan keselarasan antarmodalitas
        **Pertanyaan.** Apakah seluruh volume berukuran, ber-*spacing*, dan berorientasi sama, dan apakah keempat
        modalitas serta segmentasi berada pada grid yang sama (sudah ter-registrasi)?
    '''),
    C(r'''
        geo = pd.DataFrame({
            "nilai": [", ".join(f"{k} ({v})" for k, v in P[c].value_counts().items())
                      for c in ("shape", "spacing", "axcodes", "seg_labels")]
                     + [f"{P['same_affine_all'].mean():.0%} pasien", f"{P['same_shape_all'].mean():.0%} pasien"]},
            index=["ukuran volume", "voxel spacing (mm)", "orientasi berkas", "label segmentasi",
                   "affine identik (4 modalitas + segmentasi)", "ukuran identik (4 modalitas + segmentasi)"])
        display(geo)
    '''),
    M(r'''
        **Keputusan.** Seluruh volume sudah 240 × 240 × 155 dengan *spacing* 1 mm isotropik dan keempat
        modalitas berada pada grid yang sama. Preprocessing tidak memerlukan *resampling* maupun registrasi.
        Volume hanya diputar ke orientasi RAS+ supaya sumbu ketiga selalu aksial, dan satu mask serta satu indeks
        slice berlaku untuk keempat modalitas.
    '''),
    M(r'''
        ## B5 · Kesamaan brain mask antarmodalitas
        **Pertanyaan.** Apakah daerah otak (voxel bukan nol) sama pada keempat modalitas?
    '''),
    C(r'''
        dice = pd.read_csv(paths.audit_dir() / "mask_dice.csv")
        low = dice[dice["dice_min"] < CFG["audit"]["mask_dice_min"]]
        md(f"Dice minimum antarmodalitas: median {dice['dice_min'].median():.4f}; **{len(low)} pasien** di bawah "
           f"{CFG['audit']['mask_dice_min']}.")
        display(low[["pid", "dice_min"]].assign(keterangan=low["pid"].map(CFG["audit"]["mask_known_anomalies"]))
                .set_index("pid").round(3))
    '''),
    M(r'''
        **Keputusan.** Mask identik pada hampir seluruh pasien, dengan 3 anomali yang sudah diperiksa. Brain mask
        yang dipakai adalah ***common mask***, irisan voxel bukan nol keempat modalitas. Irisan ini memotong
        perbedaan di tepi otak dan membuang daerah di luar otak pada T1 pasien 0016 yang tidak di-*skull-strip*.
        Ketiga pasien tetap masuk analisis.
    '''),
    M(r'''
        ## B6 · Intensitas dan koreksi bias field
        **Pertanyaan.** (1) Apakah skala intensitas sama antarpasien? (2) Apakah ada nilai ekstrem di ujung
        sebaran? (3) Apakah berkas `_bias` (sudah dikoreksi *bias field*) lebih seragam daripada berkas mentah?

        Ukuran ketidakseragaman yang dipakai: koefisien variasi median intensitas per slice aksial, hanya pada
        slice yang luas otaknya minimal separuh luas maksimum. *Bias field* membuat intensitas jaringan yang sama
        berubah perlahan dari satu daerah ke daerah lain, sehingga nilai ini turun bila koreksinya berhasil.
    '''),
    C(r'''
        b = I[I["version"] == "bias"]
        scale = b.groupby("modality").agg(median_p50=("p50", "median"), min_p50=("p50", "min"), max_p50=("p50", "max"),
                                          cv_p50=("p50", lambda s: s.std() / s.mean()))
        rt_ = b.assign(r=b["max"] / b["p99"]).groupby("modality")["r"]
        tail = pd.DataFrame({"maks / p99 (median)": rt_.median(), "maks / p99 (persentil 90)": rt_.quantile(.9)})
        md("### (1) dan (2) Skala intensitas antarpasien dan ujung sebaran (berkas `_bias`)")
        display(scale.join(tail).loc[list(MODALITIES)].round(2))

        wide = I.pivot_table(index=["pid", "modality"], columns="version", values="slice_median_cv").dropna()
        cmp = wide.groupby("modality").agg(mentah=("mentah", "median"), bias=("bias", "median"))
        cmp["% pasien bias < mentah"] = wide.assign(b=wide["bias"] < wide["mentah"]).groupby("modality")["b"].mean() * 100
        md("### (3) Ketidakseragaman intensitas: mentah dibanding `_bias` (median antarpasien)")
        display(cmp.loc[list(MODALITIES)].round(3))

        fig, ax = plt.subplots(figsize=(9, 3.6))
        pos = np.arange(len(MODALITIES))
        for k, (ver, col) in enumerate((("mentah", "#b7d3f6"), ("bias", viz.PALETTE[0]))):
            data = [wide.xs(m, level="modality")[ver].values for m in MODALITIES]
            bp = ax.boxplot(data, positions=pos + (k - 0.5) * 0.35, widths=0.3, patch_artist=True, showfliers=False)
            for patch in bp["boxes"]:
                patch.set_facecolor(col)
            ax.plot([], [], color=col, lw=8, label=ver)
        ax.set_xticks(pos, MODALITIES); ax.set_ylabel("CV median per slice"); ax.legend()
        viz.style(ax); plt.tight_layout(); save_show(fig, "b6_intensity_nonuniformity", "eda")
    '''),
    C(r'''
        # Contoh satu pasien: mentah, _bias, dan setelah normalisasi (clip persentil 1-99 lalu z-score di mask)
        import nibabel as nib
        from src.data.preprocess import brain_mask, load_ras, normalize

        mod = "T1c"
        d = wide.xs(mod, level="modality")
        pid = (d["mentah"] - d["bias"]).idxmax()          # pasien dengan perbaikan terbesar
        row = man.set_index("pid").loc[pid]
        bias_p = paths.ROOT / row[f"path_{mod}"]
        raw_p = bias_p.with_name(bias_p.name.replace(f"{CFG['file_suffix']}.nii.gz", ".nii.gz"))
        vols = [load_ras(paths.ROOT / row[f"path_{m}"]) for m in MODALITIES]
        mask = brain_mask(vols)
        z = int(P.set_index("pid").loc[pid, "z_c"])
        raw, bias = load_ras(raw_p), vols[MODALITIES.index(mod)]
        normed = normalize(bias, mask, CFG["preprocess"]["clip_percentiles"])
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
        for ax, img, t in zip(axes, (raw, bias, normed), ("mentah", "_bias", "_bias, clip 1–99 + z-score")):
            viz.show_slice(ax, np.where(mask, img, 0)[:, :, z], f"{pid} {mod} z={z}: {t}", robust=True)
        plt.tight_layout(); save_show(fig, "b6_normalization_example", "eda")
    '''),
    M(r'''
        **Keputusan.**
        1. Skala intensitas berbeda jauh antarpasien. Median intensitas otak pasien tertinggi 10–26 kali
           pasien terendah (tergantung modalitas), karena MRI tidak memiliki satuan baku. Normalisasi dilakukan
           **per pasien per modalitas** dengan *z-score* di dalam brain mask.
        2. Nilai maksimum di dalam otak rata-rata 1,3–1,8 kali persentil 99, dan lebih tinggi lagi pada sebagian
           pasien. Ekor sebaran ini berasal dari sedikit voxel yang sangat terang, misalnya pembuluh darah pada
           T1c. Supaya voxel ini tidak menggeser rata-rata dan simpangan baku *z-score*, intensitas di-*clip* ke
           persentil 1–99 di dalam mask (Pers. 2.1 proposal).
        3. Berkas `_bias` lebih seragam daripada berkas mentah pada sebagian besar pasien. Berkas `_bias` yang
           disediakan dataset dipakai, sehingga koreksi *bias field* tidak perlu dikerjakan ulang.
    '''),
    M(r'''
        ## B7 · Ukuran otak dan tumor setelah crop dan resize
        **Pertanyaan.** Setiap slice di-*crop* ke *bounding box* bujur sangkar di sekitar otak (margin 5%) lalu
        di-*resize* ke 224 × 224. Berapa faktor skalanya, berapa diameter tumor dalam piksel dan dalam *patch*
        DINOv2 (14 piksel), dan apakah ada bagian tumor yang terpotong oleh *crop*?
    '''),
    C(r'''
        size = pd.DataFrame({
            "sisi bbox (voxel)": P["bbox_side"].describe(percentiles=[.1, .5, .9]),
            "faktor skala ke 224": P["scale_224"].describe(percentiles=[.1, .5, .9]),
            "diameter lesi (piksel 224)": P["lesi_diam_px224"].describe(percentiles=[.1, .5, .9]),
            "diameter core (piksel 224)": P["core_diam_px224"].describe(percentiles=[.1, .5, .9]),
            "diameter core (patch 14 px)": P["core_diam_patches"].describe(percentiles=[.1, .5, .9]),
        }).loc[["min", "10%", "50%", "90%", "max"]]
        display(size.round(2))
        md(f"Bagian lesi di slice terpakai yang berada di dalam bbox: minimum "
           f"**{P['lesi_frac_in_bbox'].min():.4f}** (median {P['lesi_frac_in_bbox'].median():.4f}; "
           f"{P['lesi_frac_in_bbox'].notna().sum()} pasien yang lesinya ada di slice terpakai). "
           f"Core lebih kecil dari 1 patch: **{(P['core_diam_patches'] < 1).sum()} pasien**.")
    '''),
    M(r'''
        **Keputusan.**
        1. Sisi kotak otak 162–229 voxel, sehingga *resize* ke 224 hampir tidak mengubah skala (faktor median
           1,16). Resolusi asli tidak terbuang, dan 224 sama dengan ukuran input pretraining DINOv2.
        2. *Bounding box* dari brain mask tidak memotong tumor, sehingga margin 5% cukup.
        3. Core tumor pada slice terbesarnya selebar sekitar 3 *patch* DINOv2 (median). Pada 10% pasien core
           kurang dari 1,4 *patch*. Tumor sekecil ini hanya mengisi sedikit token, sehingga ciri tumornya mudah
           tertutup ciri otak normal. Ini dicatat sebagai keterbatasan, bukan alasan mengubah ukuran input.
    '''),

    # ------------------------------------------------------------------ C
    M(r'''
        ## C8 · Letak tumor terhadap slice pusat otak
        **Pertanyaan.** Slice pusat (z_c) adalah slice dengan luas otak terbesar, ditentukan dari brain mask saja.
        Di mana pusat massa tumor terhadap z_c, dan berapa slice tebal tumor? Nilai positif berarti ke arah kepala
        (atas).
    '''),
    C(r'''
        pos = pd.DataFrame({r: {
            "pasien": int(P[f"{r}_voxels"].gt(0).sum()),
            "pusat − z_c (median)": (P[f"{r}_z_centroid"] - P["z_c"]).median(),
            "pusat − z_c (Q1)": (P[f"{r}_z_centroid"] - P["z_c"]).quantile(.25),
            "pusat − z_c (Q3)": (P[f"{r}_z_centroid"] - P["z_c"]).quantile(.75),
            "% pasien pusat di atas z_c": 100 * (P[f"{r}_z_centroid"] - P["z_c"]).dropna().gt(0).mean(),
            "tebal (median)": (P[f"{r}_z_max"] - P[f"{r}_z_min"] + 1).median(),
            "tebal (persentil 90)": (P[f"{r}_z_max"] - P[f"{r}_z_min"] + 1).quantile(.9),
        } for r in eda.REGIONS}).T
        display(pos.round(1))
        N_A, STEP = CFG["preprocess"]["n_anchors"], CFG["preprocess"]["anchor_step"]
        W_LO, W_HI = -STEP * (N_A // 2) - 1, STEP * (N_A - N_A // 2 - 1) + 2      # tepi jendela relatif z_c
        md(f"Tinggi otak: median **{P['brain_slices'].median():.0f} slice** (minimum {P['brain_slices'].min()}). "
           f"Jendela {N_A} anchor × jarak {STEP} = {N_A * STEP} slice berurutan, sekitar "
           f"{N_A * STEP / P['brain_slices'].median():.0%} tinggi otak.")

        fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
        for i, r in enumerate(("lesi", "core")):
            off = (P[f"{r}_z_centroid"] - P["z_c"]).dropna()
            axes[i].hist(off, bins=40, color=viz.PALETTE[i])
            axes[i].axvspan(W_LO, W_HI, color="#999999", alpha=0.15, label=f"jendela {N_A} × {STEP}")
            axes[i].axvline(0, color="k", lw=1); axes[i].axvline(off.median(), color="k", ls="--", lw=1, label="median")
            axes[i].set_xlabel("pusat massa tumor − z_c (slice)"); axes[i].set_title(r); axes[i].legend(fontsize=8)
            viz.style(axes[i])
        plt.tight_layout(); save_show(fig, "c8_tumor_position", "eda")
    '''),
    M(r'''
        **Keputusan.** Pusat tumor cenderung sedikit di atas z_c dan tumor setebal puluhan slice, lebih tebal
        dari jendela 16 anchor × 3 (48 slice). Jendela tetap ditentukan dari brain mask dan berpusat di z_c, karena
        letak tumor tidak diketahui pada pasien baru dan segmentasi tidak boleh menjadi input. Lebar jendelanya
        dipilih di C9.
    '''),
    M(r'''
        ## C9 · Cakupan tumor menurut jumlah dan jarak anchor
        **Pertanyaan.** Expert melihat triplet slice (k−1, k, k+1) di setiap anchor. Berapa bagian tumor yang
        terlihat untuk berbagai jumlah anchor dan jarak? Biaya backbone naik sebanding jumlah anchor
        (citra per pasien = 4 modalitas × jumlah anchor).

        Ukuran: (a) median bagian voxel tumor yang terlihat; (b) persentil 10 bagian voxel tumor yang terlihat,
        yaitu cakupan pada sepersepuluh pasien terburuk; (c) jumlah pasien yang tumornya sama sekali tidak
        terlihat; (d) persentase pasien yang slice tumor terbesarnya terlihat.
    '''),
    C(r'''
        configs = [(n, s) for s in (2, 3, 4) for n in range(8, 49, 4)]
        cov = eda.coverage_table(prof, configs)
        summ = (cov.groupby(["step", "n_anchors", "region"])
                   .agg(window=("window_slices", "median"), median_seen=("frac_seen", "median"),
                        p10_seen=("frac_seen", lambda s: s.quantile(.1)), none_seen=("none_seen", "sum"),
                        max_seen=("max_slice_seen", "mean")).reset_index())

        fig, axes = plt.subplots(1, 4, figsize=(19, 3.8))
        for ax, (col, lab) in zip(axes, (("median_seen", "median voxel core terlihat"),
                                         ("p10_seen", "persentil 10 voxel core terlihat"),
                                         ("none_seen", "pasien core sama sekali tidak terlihat"),
                                         ("max_seen", "pasien slice core terbesar terlihat"))):
            for j, s in enumerate((2, 3, 4)):
                d = summ[(summ["region"] == "core") & (summ["step"] == s)]
                ax.plot(d["n_anchors"], d[col], marker="o", color=viz.PALETTE[j], label=f"jarak {s}")
            ax.axvline(16, color="#999999", ls=":", lw=1)
            ax.axvline(CFG["preprocess"]["n_anchors"], color="k", ls="--", lw=1)
            ax.set_xlabel("jumlah anchor"); ax.set_title(lab, fontsize=10); ax.legend(fontsize=8); viz.style(ax)
        plt.tight_layout(); save_show(fig, "c9_anchor_coverage", "eda")

        key = summ[summ["step"] == 3].pivot_table(index="n_anchors", columns="region",
                                                  values=["median_seen", "p10_seen", "none_seen", "max_seen"])
        key.columns = [f"{a} · {b}" for a, b in key.columns]
        md("### Jarak 3 (triplet bersambung tanpa celah)")
        display(key[[f"{m} · {r}" for m in ("median_seen", "p10_seen", "none_seen", "max_seen")
                     for r in eda.REGIONS]].round(3))
    '''),
    M(r'''
        ### Jika jendela yang dipakai digeser
        Jendela digeser beberapa slice ke atas (positif) atau ke bawah dari z_c, jumlah anchor tetap.
    '''),
    C(r'''
        shifts = list(range(-12, 13, 3))
        sh = eda.coverage_table(prof, [(N_A, STEP)], shifts)
        shs = (sh.groupby(["shift", "region"]).agg(median_seen=("frac_seen", "median"),
                                                   p10_seen=("frac_seen", lambda s: s.quantile(.1)),
                                                   none_seen=("none_seen", "sum"), max_seen=("max_slice_seen", "mean"))
                 .unstack("region"))
        shs.columns = [f"{a} · {b}" for a, b in shs.columns]
        display(shs[[f"{m} · {r}" for m in ("median_seen", "p10_seen", "none_seen", "max_seen")
                     for r in eda.REGIONS]].round(3))
        best = shs["max_seen · core"].idxmax()
        md(f"Pergeseran dengan slice core terbesar terlihat paling sering: **{best:+d} slice** "
           f"({shs.loc[best, 'max_seen · core']:.1%} pasien) dibanding {shs.loc[0, 'max_seen · core']:.1%} tanpa pergeseran.")
    '''),
    M(r'''
        **Keputusan.**
        1. **Jarak 3.** Dengan jarak 3 triplet bersambung tanpa celah. Jarak 2 memperpendek jendela sehingga
           cakupannya turun, jarak 4 menyisakan celah antartriplet. Yang menentukan cakupan adalah panjang jendela.
        2. **28 anchor.** Median voxel core terlihat sudah 0,999 pada 24 anchor, tetapi median menyembunyikan
           pasien di ujung sebaran. Persentil 10 core terlihat naik dari 0,47 (24 anchor) menjadi 0,74 (28 anchor),
           artinya sepersepuluh pasien terburuk naik dari kurang dari separuh menjadi tiga perempat core terlihat.
           Pasien tanpa core terlihat turun dari 8 (24 anchor) menjadi 4, dan slice core terbesar terlihat pada 94% pasien.
           Setelah 28, jumlah pasien tanpa core terlihat hampir tidak turun lagi (3 pada 32 anchor, 2 pada 36),
           sedangkan biaya backbone terus naik sekitar 14–17% untuk setiap tambahan 4 anchor. Persentil 10 masih
           naik pada 32 anchor (0,91), jadi 28 adalah kompromi antara cakupan dan biaya (1,75× proposal), bukan
           titik optimum yang tajam. Sisa pasien yang tumornya di luar jendela (batang otak
           atau puncak kepala) dicatat sebagai keterbatasan dan ditandai pada analisis kualitatif.
        3. **Jendela simetris.** Menggeser jendela 28 anchor ke atas hanya menambah sedikit: pasien dengan core
           tidak terlihat turun dari 4 menjadi 3 dan slice core terbesar terlihat naik dari 94% menjadi sekitar
           96–97%. Angka pergeseran terbaik berasal dari sebaran letak tumor dataset ini dan belum tentu berlaku
           di data lain, sedangkan jendela simetris hanya bergantung pada anatomi otak pasien itu sendiri. Jendela
           tetap simetris.
    '''),
    M(r'''
        ## C10 · Slice yang dibaca router
        **Pertanyaan.** Router membaca 6 anchor yang tersebar merata di jendela 28 anchor (slice tengah setiap
        triplet). Berapa pasien yang tumornya tampak di slice router, dibanding bila router hanya membaca slice
        pusat z_c?
    '''),
    C(r'''
        from src.models.router import router_anchor_index

        ridx = router_anchor_index(CFG["preprocess"]["n_anchors"]).numpy()
        rows = []
        for i, pid in enumerate(prof["pid"]):
            z_c, anchors = eda.anchors_from_area(prof["brain_area"][i], CFG["preprocess"]["n_anchors"],
                                                 CFG["preprocess"]["anchor_step"])
            for r in eda.REGIONS:
                per = prof[r][i]
                if per.sum() == 0:
                    continue
                hit = per[anchors[ridx]] > 0
                rows.append({"region": r, "pusat": per[z_c] > 0, "minimal satu": hit.any(), "jumlah": hit.sum()})
        rt = pd.DataFrame(rows).groupby("region").agg(
            slice_pusat_saja=("pusat", "mean"), minimal_satu_dari_6=("minimal satu", "mean"),
            rata_rata_slice_bertumor=("jumlah", "mean")).loc[list(eda.REGIONS)]
        display(rt.round(3))
    '''),
    M(r'''
        **Keputusan.** Slice pusat saja hanya mengenai core pada sekitar dua pertiga pasien, sedangkan 6 anchor yang
        tersebar di jendela mengenai core pada hampir seluruh pasien. Router membaca 6 anchor (diperkecil ke
        112 × 112 supaya tetap murah), bukan hanya slice pusat.
    '''),
    M(r'''
        ## Ringkasan: temuan dan keputusan
        Tabel ini diisi dari angka di atas; keputusan yang diambil tertulis di bagian masing-masing.
    '''),
    C(r'''
        pick = lambda n: summ[(summ["step"] == 3) & (summ["n_anchors"] == n) & (summ["region"] == "core")].iloc[0]
        k, k16, k24 = pick(N_A), pick(16), pick(24)
        ring = pd.DataFrame([
            ("A1", f"kelas 0 = {cls[0] / cls.sum():.0%}; {folds.iloc[:, 0].min()}–{folds.iloc[:, 0].max()} pasien kelas 0 per fold uji",
             "weighted CE, stratified, AUC / balanced accuracy / macro F1, nested CV + bootstrap"),
            ("A2", "495 pasien, tidak ada modalitas hilang", "modalitas hilang disimulasikan (15 pola)"),
            ("A3", f"IDH mutant {cy.loc[0, 'mutant'] / cy.loc[0].sum():.0%} di kelas 0 vs {cy.loc[1, 'mutant'] / cy.loc[1].sum():.0%} di kelas 1",
             "analisis subgroup IDH, peringatan confounding"),
            ("B4", "240 × 240 × 155, 1 mm, grid sama", "tanpa resampling dan registrasi, hanya RAS+"),
            ("B5", f"{len(low)} pasien Dice < 0,999", "common mask (irisan)"),
            ("B6", "skala antarpasien berbeda jauh, ekor sebaran panjang, _bias lebih seragam",
             "_bias, clip 1–99, z-score per pasien per modalitas"),
            ("B7", f"faktor skala median {P['scale_224'].median():.2f}; core median {P['core_diam_patches'].median():.1f} patch",
             "bbox bujur sangkar margin 5%, 224 × 224"),
            ("C8", f"pusat lesi median {pos.loc['lesi', 'pusat − z_c (median)']:+.0f} slice dari z_c",
             "jendela ditentukan dari brain mask, berpusat di z_c"),
            ("C9", f"core persentil 10 terlihat {k16['p10_seen']:.2f} (16) → {k24['p10_seen']:.2f} (24) → "
                   f"{k['p10_seen']:.2f} ({N_A}); tidak terlihat {int(k16['none_seen'])} → {int(k24['none_seen'])} → "
                   f"{int(k['none_seen'])} pasien",
             f"{N_A} anchor × jarak {STEP}, simetris"),
            ("C10", f"core di ≥ 1 slice router: {rt.loc['core', 'minimal_satu_dari_6']:.0%} vs slice pusat {rt.loc['core', 'slice_pusat_saja']:.0%}",
             "router membaca 6 anchor"),
        ], columns=["bagian", "temuan", "keputusan"]).set_index("bagian")
        display(ring)
    '''),
]

NOTEBOOKS = {"01b_eda.ipynb": NB01B}
