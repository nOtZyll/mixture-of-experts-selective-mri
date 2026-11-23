"""Notebook 01-04: audit, preprocessing, splitting, ekstraksi feature."""
from nb_common import C, M, SETUP, SETUP_MD, params

NB01 = [
    M(r'''
        # 01 · Audit data
        **technical.md §2.** Sebelum data diolah, kita pastikan data yang dipakai memang benar dan lengkap.
        Kriteria lulus ditetapkan **sebelum** audit dijalankan:

        | # | Pemeriksaan | Kriteria lulus |
        |---|---|---|
        | 1 | Muat keempat modalitas 5 pasien pertama | tidak ada error baca |
        | 2 | Saring studi follow-up `_FU`, hitung N, derajat, IDH | angka tercatat |
        | 3 | Kelengkapan empat modalitas | yang tidak lengkap dicatat, tidak dihapus |
        | 4 | Pola nama berkas (`_bias`) | semua studi utama punya berkas yang dipakai |
        | 5 | Setiap ID citra cocok dengan tepat satu baris metadata | 0 ID tanpa pasangan |
        | 6 | Orientasi, voxel spacing, intensitas (≥ 10 pasien) | tercatat, anomali dilaporkan |
        | 7 | Brain mask identik di keempat modalitas | Dice ≥ 0,999 (anomali yang sudah diperiksa dicatat) |

        **Output:** `data/manifest.csv` (daftar pasien + path berkas), `outputs/audit/`.
    '''),
    SETUP_MD, SETUP,
    M(r'''
        ## Menjalankan audit
        Membaca seluruh NIfTI empat modalitas secara paralel; sekitar 10–20 menit.
    '''),
    C(r'''
        from src.data import audit

        exit_code = audit.main(["--workers", "8"])
        rep = load_json(paths.audit_dir() / "audit.json")
        pd.DataFrame([{"butir": k.split("_")[0], "pemeriksaan": k.split("_", 1)[1],
                       "status": "lulus" if v["passed"] else "GAGAL"}
                      for k, v in rep["checks"].items()]).set_index("butir")
    '''),
    M(r'''
        ## Jumlah pasien dan label
        Enam studi follow-up (`_FU`) dikeluarkan karena merupakan pemindaian ulang pasien yang sama.
        Label biner: **kelas 0 = derajat WHO 2–3**, **kelas 1 = derajat WHO 4**. Status IDH **bukan** input
        dan **bukan** target; hanya dipakai untuk analisis subgroup.
    '''),
    C(r'''
        manifest = pd.read_csv(paths.manifest_csv())
        counts = rep["checks"]["2_counts"]["counts"]
        print(f"folder studi {counts['n_study_folders']} (follow-up {counts['n_followup_folders']}) "
              f"-> pasien analisis {counts['n_patients']}, lengkap {int(manifest['complete'].sum())}")
        for d in rep["checks"]["2_counts"]["differences_vs_reference"]:
            print("  selisih terhadap §2.2:", d)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        g = manifest["grade"].value_counts().sort_index()
        viz.bar(axes[0], [f"derajat {i}" for i in g.index], g.values,
                color=[viz.CLASS_COLOR[int(i == 4)] for i in g.index], title="Derajat WHO")
        k = manifest["y"].value_counts().sort_index()
        viz.bar(axes[1], [viz.CLASS_LABEL[i] for i in k.index], k.values,
                color=[viz.CLASS_COLOR[i] for i in k.index], title="Kelas target (tidak seimbang ±1 : 4)")
        ct = pd.crosstab(manifest["idh"], manifest["y"])
        bottom = np.zeros(len(ct))
        for cls in ct.columns:
            axes[2].bar(ct.index, ct[cls], bottom=bottom, color=viz.CLASS_COLOR[cls],
                        label=viz.CLASS_LABEL[cls], edgecolor=viz.SURFACE, linewidth=2)
            bottom += ct[cls].to_numpy()
        for x, tot in zip(ct.index, bottom):
            axes[2].annotate(f"{int(tot)}", (x, tot), ha="center", va="bottom", fontsize=9,
                             xytext=(0, 2), textcoords="offset points")
        axes[2].set_title("Status IDH per kelas (hanya untuk subgroup)")
        axes[2].legend(fontsize=8)
        axes[2].grid(axis="x", visible=False)
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ## Butir 7 — apakah brain mask keempat modalitas sama?
        Data sudah di-*skull-strip* penyedia: voxel di luar otak bernilai **0**. Daerah "bukan nol" adalah brain
        mask. Karena keempat modalitas sudah diregistrasi, mask-nya seharusnya identik. Kesamaannya diukur dengan
        **Dice** (1 = identik). Gambar di bawah mengurutkan pasien dari Dice terendah.
    '''),
    C(r'''
        dice = pd.read_csv(paths.audit_dir() / "mask_dice.csv").sort_values("dice_min").reset_index(drop=True)
        known = CFG["audit"]["mask_known_anomalies"]
        thr = CFG["audit"]["mask_dice_min"]

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(np.arange(len(dice)), dice["dice_min"].clip(lower=0.9855), color=viz.PALETTE[0],
                marker="o", markersize=3, linewidth=1)
        ax.axhline(thr, color=viz.PALETTE[7], linestyle="--", linewidth=1)
        ax.text(len(dice) * 0.7, thr, f" ambang {thr}", va="bottom", color=viz.PALETTE[7], fontsize=9)
        ax.set_ylim(0.985, 1.0015)
        for i, r in dice[dice["dice_min"] < thr].iterrows():
            note = "" if r["dice_min"] >= 0.985 else f" (Dice {r['dice_min']:.3f}, di luar skala)"
            ax.annotate(r["pid"] + note, (i, max(r["dice_min"], 0.9855)), xytext=(15, 10 + 12 * i),
                        textcoords="offset points", fontsize=8, arrowprops={"arrowstyle": "-", "color": viz.MUTED})
        ax.set_xlabel("pasien (diurutkan dari Dice terendah)")
        ax.set_ylabel("Dice minimum antarmodalitas")
        ax.set_title(f"Kesamaan brain mask: {(dice['dice_min'] >= thr).sum()} dari {len(dice)} pasien ≥ {thr}")
        plt.tight_layout(); plt.show()
        pd.DataFrame([{"pid": p, "penyebab": a} for p, a in known.items()]).set_index("pid")
    '''),
    M(r'''
        ### Anomali terparah: UCSF-PDGM-0016
        Berkas `T1_bias` pasien ini tidak di-skull-strip: latar belakangnya tidak bernilai nol. Berkas `T1` mentah
        dan modalitas lain normal. Garis oranye = batas daerah bukan nol. Pada preprocessing, common brain mask
        berupa **irisan** keempat modalitas, sehingga latar T1 ini otomatis terpotong.
    '''),
    C(r'''
        from src.data.preprocess import load_ras

        pid = "UCSF-PDGM-0016"
        folder = paths.data_dir() / f"{pid}_nifti"
        names = ["T1_bias", "T1", "T1c_bias", "FLAIR_bias"]
        vols = {n: load_ras(folder / f"{pid}_{n}.nii.gz") for n in names}
        z = int((vols["T1c_bias"] != 0).sum(axis=(0, 1)).argmax())

        fig, axes = plt.subplots(1, len(names), figsize=(16, 4.4))
        for ax, (n, v) in zip(axes, vols.items()):
            viz.show_slice(ax, v[:, :, z], f"{n}\nvoxel bukan nol: {(v != 0).mean():.0%} volume", robust=True)
            ax.contour((v[:, :, z] != 0).T, levels=[0.5], colors=[viz.PALETTE[1]], linewidths=1)
        fig.suptitle(f"{pid}, slice aksial z = {z}")
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ## Butir 6 — geometri
        Orientasi asli (sebelum dikonversi ke RAS+), ukuran volume, dan voxel spacing pada pasien sampel.
    '''),
    C(r'''
        geo = pd.read_csv(paths.audit_dir() / "geometry.csv")
        print("anomali:", rep["checks"]["6_geometry"]["anomalies"] or "tidak ada")
        geo.groupby("modality")[["axcodes", "shape", "spacing"]].agg(
            lambda s: ", ".join(f"{k} ({v})" for k, v in s.value_counts().items()))
    '''),
    C(r'''
        # Laporan lengkap
        md((paths.audit_dir() / "audit_report.md").read_text(encoding="utf-8"))
    '''),
]

NB02 = [
    M(r'''
        # 02 · Preprocessing
        **technical.md §3.** Setiap pasien diolah sekali, lalu disimpan sebagai `cache/img/{pid}.npz`.

        | Langkah | Apa yang dilakukan | Kenapa |
        |---|---|---|
        | 1 | Orientasi RAS+ | sumbu ke-3 selalu aksial, sama untuk semua pasien |
        | 2 | Common brain mask + clip persentil 1–99 + Z-Score di dalam mask (Pers. 2.1–2.2) | skala intensitas MRI tidak baku; tiap modalitas & pasien dinormalkan sendiri |
        | 3 | Pilih slice pusat `z_c` (luas otak terbesar) + **28 anchor** berjarak 3 slice | slice dipilih dari mask, bukan dari modalitas tertentu; 28 (proposal awal 16) karena cek cakupan tumor di bawah dan EDA notebook 01b |
        | 4 | Tiap anchor `k` → triplet 2.5D `(k−1, k, k+1)` sebagai 3 channel (Pers. 2.3) | backbone 2D menerima 3 channel; tetangga memberi konteks 3D |
        | 5 | Crop bounding box otak (+5%, bujur sangkar) → resize 224 × 224 | ukuran input backbone |

        Tanpa normalisasi ImageNet dan tanpa augmentasi (§3, §22 butir 7).
    '''),
    SETUP_MD, SETUP,
    M(r'''
        ## Contoh satu pasien, langkah demi langkah
        Ganti `PID` untuk melihat pasien lain.
    '''),
    C(r'''
        from src.data import preprocess as pp

        PCFG = CFG["preprocess"]
        manifest = pd.read_csv(paths.manifest_csv()).query("complete == 1").set_index("pid")
        PID = "UCSF-PDGM-0004"
        row = manifest.loc[PID]
        raw = [pp.load_ras(ROOT / row[f"path_{m}"]) for m in MODALITIES]       # langkah 1: RAS+
        print(f"{PID} | derajat {row['grade']} | IDH {row['idh']} | ukuran volume {raw[0].shape} (X, Y, Z)")
    '''),
    M(r'''
        ### Sebelum normalisasi
        Rentang intensitas mentah berbeda jauh antarmodalitas (dan antarpasien). Histogram hanya voxel di dalam otak.
    '''),
    C(r'''
        mask = pp.brain_mask(raw)
        z_c, anchors = pp.select_slices(mask, PCFG["n_anchors"], PCFG["anchor_step"])

        fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), gridspec_kw={"height_ratios": [1.4, 1]})
        for i, m in enumerate(MODALITIES):
            vals = raw[i][mask]
            viz.show_slice(axes[0, i], raw[i][:, :, z_c], f"{m} mentah (z = {z_c})", robust=True)
            axes[1, i].hist(vals, bins=120, color=viz.MOD_COLOR[m])
            axes[1, i].set_title(f"{m}: rentang {vals.min():.0f} – {vals.max():.0f}", fontsize=9)
            axes[1, i].set_yticks([])
        fig.suptitle("SEBELUM normalisasi: skala intensitas tiap modalitas berbeda")
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ### Langkah 2a — common brain mask
        Voxel dianggap otak hanya jika **keempat** modalitas bernilai bukan nol (irisan). Mask yang sama dipakai
        untuk normalisasi, pemilihan slice, dan crop.
    '''),
    C(r'''
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
        viz.show_slice(axes[0], raw[1][:, :, z_c], "T1c + batas common brain mask", robust=True)
        axes[0].contour(mask[:, :, z_c].T, levels=[0.5], colors=[viz.PALETTE[1]], linewidths=1.2)
        viz.show_slice(axes[1], mask[:, :, z_c], f"common brain mask ({mask.sum():,} voxel di seluruh volume)",
                       vmin=0, vmax=1)
        plt.tight_layout(); plt.show()
        show_source(pp.brain_mask, pp.normalize)
    '''),
    M(r'''
        ### Langkah 2b — clip persentil 1–99 dan Z-Score di dalam mask
        $\tilde x = \mathrm{clip}(x, p_1, p_{99})$, lalu $z = (\tilde x - \mu_{\text{mask}}) / \sigma_{\text{mask}}$.
        Statistik dihitung **per pasien per modalitas**; voxel di luar otak diisi 0.
    '''),
    C(r'''
        norm = [pp.normalize(v, mask, PCFG["clip_percentiles"]) for v in raw]

        fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), gridspec_kw={"height_ratios": [1.4, 1]})
        for i, m in enumerate(MODALITIES):
            vals = norm[i][mask]
            viz.show_slice(axes[0, i], norm[i][:, :, z_c], f"{m} setelah Z-Score", vmin=-2.5, vmax=2.5)
            axes[1, i].hist(vals, bins=120, range=(-4, 4), color=viz.MOD_COLOR[m])
            axes[1, i].set_title(f"{m}: rata-rata {vals.mean():.2f}, SD {vals.std():.2f}", fontsize=9)
            axes[1, i].set_yticks([])
        fig.suptitle("SESUDAH normalisasi: keempat modalitas berada di skala yang sama")
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ### Langkah 3 — slice pusat dan 28 anchor
        `z_c` = slice aksial dengan luas otak terbesar. Anchor: `z_c + 3j`, `j = −14 … 13`, dijepit agar tetangga
        `k ± 1` tetap di dalam otak.
    '''),
    C(r'''
        area = mask.sum(axis=(0, 1))
        x_mid = int(np.nonzero(mask.any(axis=(1, 2)))[0].mean())

        fig, (a0, a1) = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw={"width_ratios": [1.5, 1]})
        a0.fill_between(np.arange(len(area)), area, color="#cde2fb", linewidth=0)
        a0.plot(area, color=viz.INK2, linewidth=1)
        for k in anchors:
            a0.axvline(k, color=viz.PALETTE[0], linewidth=1)
        a0.axvline(z_c, color=viz.PALETTE[1], linewidth=2.5, label=f"slice pusat z_c = {z_c}")
        a0.set_xlabel("indeks slice aksial z"); a0.set_ylabel("luas otak (voxel)")
        a0.set_title(f"Luas otak per slice; garis biru = {len(anchors)} anchor")
        a0.legend()
        a1.imshow(norm[3][x_mid].T, cmap="gray", origin="lower", vmin=-2.5, vmax=2.5)
        for k in anchors:
            a1.axhline(k, color=viz.PALETTE[0], linewidth=0.8)
        a1.axhline(z_c, color=viz.PALETTE[1], linewidth=2)
        a1.set_xticks([]); a1.grid(False); a1.set_ylabel("z")
        a1.set_title("Potongan sagital FLAIR dan posisi anchor")
        plt.tight_layout(); plt.show()
        print("anchor:", anchors.tolist())
        show_source(pp.select_slices)
    '''),
    M(r'''
        ### Langkah 4 — input 2.5D
        Tiap anchor `k` menjadi citra 3 channel dari slice `k−1, k, k+1` (Pers. 2.3). Di bawah: satu anchor T1c.
    '''),
    C(r'''
        k = int(anchors[len(anchors) // 2])
        trip = np.stack([norm[1][:, :, k - 1], norm[1][:, :, k], norm[1][:, :, k + 1]])

        fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
        for j, z in enumerate((k - 1, k, k + 1)):
            viz.show_slice(axes[j], trip[j], f"T1c channel {j}: slice z = {z}", vmin=-2.5, vmax=2.5)
        rgb = np.clip((trip.transpose(2, 1, 0) + 2.5) / 5, 0, 1)
        axes[3].imshow(rgb, origin="lower"); axes[3].axis("off")
        axes[3].set_title("ketiga channel digabung (ditampilkan sebagai RGB)", fontsize=9)
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ### Langkah 5 — crop dan resize
        Bounding box gabungan mask pada semua slice yang dipakai, diperluas 5% tiap sisi, dijadikan bujur sangkar.
        Kotak yang sama dipakai untuk keempat modalitas dan semua slice pasien itu, lalu di-resize ke 224 × 224.
    '''),
    C(r'''
        from matplotlib.patches import Rectangle

        r0, c0, side = pp.square_bbox(mask, pp.used_slices(z_c, anchors), PCFG["bbox_margin"])
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        viz.show_slice(ax, norm[3][:, :, z_c], f"FLAIR z = {z_c}: kotak {side} × {side} → 224 × 224",
                       vmin=-2.5, vmax=2.5)
        ax.add_patch(Rectangle((r0 - 0.5, c0 - 0.5), side, side, fill=False, edgecolor=viz.PALETTE[1], linewidth=2))
        plt.tight_layout(); plt.show()
        show_source(pp.square_bbox, pp.preprocess_arrays)
    '''),
    M(r'''
        ## Sebelum vs sesudah preprocessing
        Baris atas: slice pusat mentah. Baris bawah: hasil akhir yang juga menjadi **input router** (tensor `(4, 224, 224)`).
    '''),
    C(r'''
        res = pp.preprocess_arrays(raw)
        print("input expert x:", res["x"].shape, res["x"].dtype, "| input router center:", res["center"].shape)

        fig, axes = plt.subplots(2, 4, figsize=(16, 8.4))
        for i, m in enumerate(MODALITIES):
            viz.show_slice(axes[0, i], raw[i][:, :, z_c],
                           f"SEBELUM · {m}\n{raw[i].shape[0]}×{raw[i].shape[1]}, rentang "
                           f"{raw[i][mask].min():.0f}–{raw[i][mask].max():.0f}", robust=True)
            viz.show_slice(axes[1, i], res["center"][i].astype(np.float32),
                           f"SESUDAH · {m}\n224×224, Z-Score, crop otak", vmin=-2.5, vmax=2.5)
        fig.suptitle(f"{PID}: slice pusat z = {z_c}")
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ### Seluruh input expert: 4 modalitas × 28 anchor
        Ditampilkan channel tengah tiap triplet. Inilah yang nanti masuk ke backbone (112 citra per pasien).
    '''),
    C(r'''
        n_a = res["x"].shape[1]
        fig, axes = plt.subplots(4, n_a, figsize=(1.1 * n_a, 5.2))
        for i, m in enumerate(MODALITIES):
            for a in range(res["x"].shape[1]):
                viz.show_slice(axes[i, a], res["x"][i, a, 1].astype(np.float32),
                               f"z={res['anchors'][a]}" if i == 0 else "", vmin=-2.5, vmax=2.5)
            axes[i, 0].set_ylabel(m, fontsize=11)
            axes[i, 0].yaxis.label.set_visible(True)
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ## Apakah anchor sudah menangkap tumor di setiap pasien?
        Anchor dipilih dari brain mask, **tanpa** melihat letak tumor. Jadi perlu dicek: adakah pasien yang
        tumornya jatuh di luar slice yang dilihat model? Segmentasi tumor dari penyedia dipakai **hanya** untuk
        cek ini, tidak pernah sebagai input.

        - Slice yang dilihat expert = triplet `(k−1, k, k+1)` dari tiap anchor. Dengan jarak 3, triplet-triplet ini
          bersambung tanpa celah: 28 anchor mencakup 84 slice berurutan di sekitar `z_c` (16 anchor: 48 slice).
        - Tiga wilayah tumor: **lesi** (seluruh label, termasuk edema), **core** (nekrosis + enhancing, label 1 dan 4),
          **enhancing** (label 4).

        **Temuan.** Dengan konfigurasi proposal awal (16 anchor × jarak 3), 14 dari 495 pasien lesinya sama sekali
        tidak terlihat dan 30 dari 424 pasien core-nya tidak terlihat; yang terlewat lebih banyak di kelas
        minoritas. Median rentang lesi 63 slice, lebih panjang dari jendela 48 slice, dan tumor cenderung berada
        di atas `z_c`. Berdasarkan EDA notebook 01b (bagian C9), preprocessing memakai **28 anchor × jarak 3**:
        pasien tanpa lesi terlihat tinggal 3 dan tanpa core terlihat tinggal 4, dan sepersepuluh pasien terburuk
        masih melihat tiga perempat core-nya. Konfigurasi proposal awal dan beberapa alternatif tetap dihitung
        di bawah sebagai pembanding.

        Cek ini membaca NIfTI langsung, jadi bisa dijalankan **sebelum** preprocessing penuh (sekitar 10–15 menit).
        Hasil disimpan; set `RERUN = True` untuk menghitung ulang.
    '''),
    C(r'''
        from src.data import lesion_check as lc

        RERUN = False
        REGION_COLOR = {"lesi": viz.PALETTE[2], "core": viz.PALETTE[7], "enhancing": viz.PALETTE[6]}
        cov_path = paths.preprocess_dir() / "tumor_slice_coverage.csv"
        tsc = lc.run(workers=8) if (RERUN or not cov_path.exists()) else pd.read_csv(cov_path)
        ok = tsc[(tsc["error"].fillna("") == "") & (tsc["tumor_voxels"] > 0)]
        cur = ok[(ok["n_anchors"] == lc.CURRENT[0]) & (ok["step"] == lc.CURRENT[1])]
        print("pasien error:", sorted(set(tsc.loc[tsc["error"].fillna("") != "", "pid"])) or "tidak ada")
        print("pasien tanpa segmentasi lesi:",
              sorted(set(tsc.loc[(tsc["tumor_voxels"] == 0) & (tsc["region"] == "lesi"), "pid"])) or "tidak ada")
    '''),
    M(r'''
        ### Jawaban langsung: 28 × 3 (dipakai) dibandingkan 16 × 3 (proposal awal)
    '''),
    C(r'''
        prop = ok[(ok["n_anchors"] == lc.PROPOSAL[0]) & (ok["step"] == lc.PROPOSAL[1])]
        CMP = [(lc.CURRENT, cur), (lc.PROPOSAL, prop)]
        grade = manifest["grade"]
        for cfg, df_ in CMP:
            md(f"#### {lc.config_label(*cfg)}")
            for region in lc.REGIONS:
                d = df_[df_["region"] == region]
                miss = d.loc[d["n_triplets_with_tumor"] == 0, "pid"].tolist()
                by_grade = pd.Series([grade[p] for p in miss], dtype=int).value_counts().sort_index().to_dict()
                text = (f"**{region}**: {len(d) - len(miss)} dari {len(d)} pasien tertangkap minimal satu triplet; "
                        f"median {d['n_triplets_with_tumor'].median():.0f} dari {cfg[0]} triplet berisi tumor, "
                        f"median {d['frac_voxels_seen'].median():.1%} voxel terlihat.")
                text += (f" **Belum tertangkap ({len(miss)}, per derajat {by_grade}):** {', '.join(miss)}."
                         if miss else " Tidak ada pasien yang terlewat.")
                md(text)

        fig, axes = plt.subplots(len(CMP), 3, figsize=(18, 3.75 * len(CMP)), sharey="row")
        for ri, (cfg, df_) in enumerate(CMP):
            for ax, region in zip(axes[ri], lc.REGIONS):
                d = df_[df_["region"] == region]["n_triplets_with_tumor"]
                cnt = d.value_counts().reindex(range(0, cfg[0] + 1), fill_value=0)
                colors = [viz.INK if k == 0 else REGION_COLOR[region] for k in cnt.index]
                ax.bar(cnt.index, cnt.values, color=colors, edgecolor=viz.SURFACE, linewidth=1.5)
                ax.annotate(f"{cnt[0]} pasien\ntanpa tumor", (0, cnt[0]), xytext=(0, 8), textcoords="offset points",
                            ha="center", fontsize=8)
                ax.set_title(f"{lc.config_label(*cfg)} · {region}", fontsize=10)
                ax.set_xlabel(f"jumlah triplet bertumor (dari {cfg[0]})")
                ax.set_xlim(-1, max(lc.CURRENT[0], lc.PROPOSAL[0]) + 1)
                ax.grid(axis="x", visible=False)
            axes[ri, 0].set_ylabel("jumlah pasien")
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ### Posisi tumor terhadap rentang anchor, semua pasien
        Setiap garis vertikal = satu pasien. Biru muda = rentang slice yang dilihat expert dengan 28 × 3;
        garis biru tipis = rentang proposal awal 16 × 3; merah = rentang tumor core. Sumbu y relatif terhadap
        slice pusat `z_c`. Tanda × = core sama sekali tidak terlihat dengan 28 × 3.
    '''),
    C(r'''
        d = cur[cur["region"] == "core"].copy()
        for a, b in [("rel_lo", "tumor_z_min"), ("rel_hi", "tumor_z_max")]:
            d[a] = d[b] - d["z_c"]
        d["a_lo"] = d["anchor_z_min"] - 1 - d["z_c"]
        d["a_hi"] = d["anchor_z_max"] + 1 - d["z_c"]
        d["mid"] = (d["rel_lo"] + d["rel_hi"]) / 2
        d = d.sort_values("mid").reset_index(drop=True)
        x = np.arange(len(d))
        miss = (d["n_triplets_with_tumor"] == 0).to_numpy()

        fig, ax = plt.subplots(figsize=(17, 5.5))
        pr = prop[prop["region"] == "core"].set_index("pid").loc[d["pid"]]
        ax.vlines(x, d["a_lo"], d["a_hi"], color="#cde2fb", linewidth=2.2, label="dilihat expert, 28 × 3 (anchor ± 1)")
        ax.vlines(x - 0.3, pr["anchor_z_min"].to_numpy() - 1 - d["z_c"].to_numpy(),
                  pr["anchor_z_max"].to_numpy() + 1 - d["z_c"].to_numpy(), color=viz.PALETTE[0], linewidth=0.6,
                  label="proposal awal 16 × 3")
        ax.vlines(x, d["rel_lo"], d["rel_hi"], color=REGION_COLOR["core"], linewidth=1.1, label="rentang tumor core")
        ax.scatter(x[miss], d.loc[miss, "mid"], marker="x", s=50, color=viz.INK, zorder=5, label="core tidak terlihat")
        ax.axhline(0, color=viz.INK2, linewidth=0.8)
        ax.set_xlim(-2, len(d) + 1)
        ax.set_xlabel("pasien (diurutkan menurut posisi tumor)"); ax.set_ylabel("z − z_c (slice)")
        ax.legend(loc="upper left"); ax.grid(axis="x", visible=False)
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ### Pembanding: bagaimana jika jumlah atau jarak anchor diubah?
        Tabel untuk ketiga wilayah; grafik untuk tumor core. Biru = konfigurasi yang dipakai.
    '''),
    C(r'''
        summ = lc.summary(ok)
        display(summ.round(3))

        s = summ.xs("core", level="region")
        fig, axes = plt.subplots(1, 3, figsize=(18, 3.8), sharey=True)
        cols = [("tanpa triplet bertumor", "pasien tanpa core terlihat", "{:.0f}"),
                ("voxel terlihat (median)", "porsi voxel core terlihat, median", "{:.1%}"),
                ("voxel terlihat (min)", "porsi voxel core terlihat, pasien terburuk", "{:.1%}")]
        for ax, (col, title, fmt) in zip(axes, cols):
            colors = [viz.PALETTE[0] if "dipakai" in c else viz.LIGHT for c in s.index]
            ax.barh(s.index, s[col], color=colors, edgecolor=viz.SURFACE, linewidth=2)
            for y_, v in enumerate(s[col]):
                ax.text(v, y_, "  " + fmt.format(v), va="center", fontsize=9)
            ax.set_title(title); ax.grid(axis="y", visible=False)
        axes[0].invert_yaxis()
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ### Tiga pasien dengan cakupan core terendah
        Sagital FLAIR pada posisi tumor terbesar. Hijau = lesi (termasuk edema), merah = core,
        pita biru = slice yang dilihat expert.
    '''),
    C(r'''
        worst = cur[cur["region"] == "core"].nsmallest(3, "frac_voxels_seen")
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.8))
        for ax, (_, r) in zip(axes, worst.iterrows()):
            mrow = manifest.loc[r["pid"]]
            fl = pp.load_ras(ROOT / mrow["path_FLAIR"])
            seg = pp.load_ras(pp.tumor_path(ROOT / mrow["path_T1"]))
            lesion, core = seg > 0, (seg == 1) | (seg == 4)
            x_t = int(lesion.sum(axis=(1, 2)).argmax())
            lo, hi = np.percentile(fl[fl != 0], [1, 99])
            ax.imshow(fl[x_t].T, cmap="gray", origin="lower", vmin=lo, vmax=hi)
            ax.axhspan(r["anchor_z_min"] - 1, r["anchor_z_max"] + 1, color=viz.PALETTE[0], alpha=0.2, linewidth=0)
            for region_mask, col in [(lesion, REGION_COLOR["lesi"]), (core, REGION_COLOR["core"])]:
                if region_mask[x_t].any():
                    ax.contour(region_mask[x_t].T, levels=[0.5], colors=[col], linewidths=1.3)
            ax.set_title(f"{r['pid']}: core terlihat {r['frac_voxels_seen']:.0%}, "
                         f"{int(r['n_triplets_with_tumor'])} triplet", fontsize=9)
            ax.set_xticks([]); ax.grid(False); ax.set_ylabel("z")
        plt.tight_layout(); plt.show()
    '''),
    C(r'''
        # Contoh pasien PID di atas: tumor (merah) terhadap posisi anchor
        tumor = pp.load_ras(pp.tumor_path(ROOT / row["path_T1"])) > 0
        x_t = int(tumor.sum(axis=(1, 2)).argmax()) if tumor.any() else x_mid
        fig, ax = plt.subplots(figsize=(6, 5.5))
        ax.imshow(norm[3][x_t].T, cmap="gray", origin="lower", vmin=-2.5, vmax=2.5)
        if tumor.any():
            ax.contour(tumor[x_t].T, levels=[0.5], colors=[viz.PALETTE[7]], linewidths=1.5)
        for k in anchors:
            ax.axhspan(k - 1, k + 1, color=viz.PALETTE[0], alpha=0.25, linewidth=0)
        ax.set_xticks([]); ax.grid(False); ax.set_ylabel("z")
        ax.set_title(f"{PID}: sagital FLAIR, tumor (merah) dan anchor ± 1 (biru)")
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ## Menjalankan preprocessing untuk semua pasien
        Pasien yang berkasnya sudah ada di `cache/img/` dilewati (tambahkan `"--overwrite"` untuk mengulang).
        Langkah terlama di tahap data, sekitar 30–60 menit.
    '''),
    C(r'''
        exit_code = pp.main(["--workers", "6"])
        n_files = len(list(paths.img_cache_dir().glob("*.npz")))
        size_gb = sum(f.stat().st_size for f in paths.img_cache_dir().glob("*.npz")) / 1e9
        print(f"{n_files} berkas, {size_gb:.1f} GB")
    '''),
    M(r'''
        ## Visual check hasil akhir
        FLAIR slice pusat dari 12 pasien acak setelah preprocessing. Periksa: otak utuh, di tengah, tidak terpotong.
    '''),
    C(r'''
        from src.data.images import load_patient_images

        sample = manifest.sample(12, random_state=0).index
        fig, axes = plt.subplots(3, 4, figsize=(15, 11.5))
        for ax, pid in zip(axes.ravel(), sample):
            _, center = load_patient_images(pid)
            viz.show_slice(ax, center[3].astype(np.float32), f"{pid} · derajat {manifest.loc[pid, 'grade']}",
                           vmin=-2.5, vmax=2.5)
        plt.tight_layout(); plt.show()
    '''),
]

NB03 = [
    M(r'''
        # 03 · Data splitting (nested CV)
        **technical.md §5, §22 butir 41.** Nested cross-validation, stratified, seed 42:

        ```
        495 pasien ── outer 5-fold: outer fold o
                        ├─ uji o (±99, ±20 kelas 0)  → hanya dinilai oleh model refit outer fold o
                        └─ dev o (±396)  ── inner 5-fold
                               cvk  : latih di 4 inner fold, kurva loss + prediksi out-of-fold di inner fold k
                               final: refit di seluruh dev o, jumlah epoch tetap → prediksi pasien uji o
        ```

        Setiap pasien **tepat sekali** menjadi pasien uji, jadi hasil akhir dinilai pada seluruh 495 pasien
        (99 kelas 0), bukan pada satu test holdout berisi 20 pasien kelas 0. Semua pemilihan (jumlah epoch,
        hyperparameter TPE, gerbang spesialisasi, konfigurasi anti-collapse, nilai operasional aturan keputusan)
        dibuat **di dalam** tiap outer fold dari inner CV saja.

        **Kenapa berubah (5 November 2026).** Pada rancangan holdout lama, fold CV yang dipakai early stopping sama
        dengan fold yang dinilai, sehingga AUC CV terlalu tinggi ±0,04 (T1c 0,903 → 0,861 bila early stopping
        dipisah), dan early stopping pada set kecil membuat titik berhenti acak. Kini tidak ada early stopping:
        jumlah epoch dipilih dari kurva loss inner CV gabungan.

        Pemeriksaan wajib: pasien uji outer fold saling lepas dan mencakup seluruh pasien; inner fold mempartisi dev;
        pasien uji outer fold o tidak pernah masuk run mana pun di outer fold o kecuali sebagai eval run final.
    '''),
    SETUP_MD, SETUP,
    C(r'''
        from src.config import ALL_RUNS, FINAL_RUN, OUTER_FOLDS
        from src.data import splits as sp

        sp.main()
        s = sp.load_splits()
        manifest = pd.read_csv(paths.manifest_csv()).query("complete == 1").sort_values("pid").reset_index(drop=True)
        ylut = dict(zip(manifest["pid"], manifest["y"]))
        sp.check_splits(s, manifest["pid"])
        for o in OUTER_FOLDS:
            test = set(s["outer"][o]["test"])
            for run in ALL_RUNS:
                r = sp.get_run(s, o, run)
                assert not set(r["train"]) & test, (o, run)
                assert (set(r["eval"]) == test) if run == FINAL_RUN else not set(r["eval"]) & test, (o, run)
        print("pemeriksaan wajib §5: lulus")
        show_source(sp.make_splits, sp.get_run)
    '''),
    C(r'''
        def row(name, ps):
            return {"set": name, "pasien": len(ps), "kelas 0": sum(ylut[p] == 0 for p in ps),
                    "kelas 1": sum(ylut[p] == 1 for p in ps)}

        rows = []
        for f in s["outer"]:
            rows += [row(f"outer {f['fold']} · uji", f["test"]), row(f"outer {f['fold']} · dev", f["dev"])]
            rows += [row(f"outer {f['fold']} · inner eval {g['fold']}", g["eval"]) for g in f["inner"]]
        pd.DataFrame(rows).set_index("set")
    '''),
    M(r'''
        ## Peta keanggotaan
        Setiap kolom = satu pasien (diurutkan menurut outer fold uji, lalu kelas). Baris = outer fold;
        warna = peran pasien di outer fold itu: inner fold eval 0–4 (dev) atau pasien uji.
    '''),
    C(r'''
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch

        test_of = {p: f["fold"] for f in s["outer"] for p in f["test"]}
        order = sorted(manifest["pid"], key=lambda p: (test_of[p], ylut[p], p))
        rows = []
        for f in s["outer"]:
            inner_of = {p: g["fold"] for g in f["inner"] for p in g["eval"]}
            rows.append([5 if p in set(f["test"]) else inner_of[p] for p in order])
        Mx = np.array(rows)
        colors = [viz.PALETTE[i] for i in (0, 2, 3, 4, 6)] + [viz.INK]
        fig, ax = plt.subplots(figsize=(16, 3.2))
        ax.imshow(Mx, aspect="auto", interpolation="nearest", cmap=ListedColormap(colors), vmin=0, vmax=5)
        ax.set_yticks(range(len(rows)), [f"outer {f['fold']}" for f in s["outer"]]); ax.set_xticks([]); ax.grid(False)
        ax.legend(handles=[Patch(color=c, label=f"inner eval {k}") for k, c in enumerate(colors[:5])] +
                  [Patch(color=colors[5], label="pasien uji")], ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.08))
        plt.tight_layout(); plt.show()
    '''),
]

NB04 = [
    M(r'''
        # 04 · Tahap 1 — ekstraksi feature (frozen backbone)
        **technical.md §4.** Satu backbone **frozen** (tidak dilatih) dipakai bersama oleh keempat modalitas.
        Tiap pasien: 4 modalitas × 28 anchor = 112 citra → 112 vektor feature (DINOv2: token CLS, 768 dimensi;
        ResNet-34: 512 dimensi). Disimpan sekali di `cache/feat/{backbone}/{pid}.npy`, bentuk `(4, 28, d)`.

        Feature pasien per modalitas = rata-rata 28 anchor. Cache ini **hanya** untuk training dan evaluasi
        performa; pengukuran biaya (notebook 11) selalu menjalankan backbone dari citra.

        Notebook ini untuk backbone **frozen** (`dinov2_vitb14` utama, `resnet34` sensitivity). Karena backbone
        tidak dilatih, cache ini sama untuk seluruh outer fold dan run.
    '''),
    SETUP_MD, SETUP, params(),
    C(r'''
        from src.data import extract_features as ef
        from src.models.backbone import load_backbone, n_trainable

        show_source(load_backbone, ef.extract_patient)
    '''),
    M(r'''
        ## Menjalankan ekstraksi
        Pasien yang sudah punya berkas feature dilewati. DINOv2 pada RTX 5090: beberapa menit.
    '''),
    C(r'''
        ef.main(["--backbone", BACKBONE])
    '''),
    C(r'''
        from src.data.datasets import FeatureBank

        bank = FeatureBank(BACKBONE, "cpu", with_centers=False)
        H, y = bank.h().numpy(), bank.y.numpy()
        print("feature pasien h:", H.shape, "(pasien, modalitas, d)")
    '''),
    M(r'''
        ## Seberapa berbeda feature antar-anchor dan antarmodalitas?
        Kiri: kemiripan kosinus antara 28 anchor FLAIR satu pasien (slice berbeda → feature berbeda).
        Kanan: kemiripan kosinus rata-rata antarmodalitas atas seluruh pasien. Kalau semua modalitas
        menghasilkan feature yang identik, expert per modalitas tidak akan punya informasi berbeda.
    '''),
    C(r'''
        def cos_matrix(A):
            A = A / np.linalg.norm(A, axis=-1, keepdims=True)
            return A @ A.T

        F = np.load(paths.feat_file(BACKBONE, bank.pids[0])).astype(np.float32)        # (4, K, d)
        Hn = H / np.linalg.norm(H, axis=-1, keepdims=True)
        S_mod = np.einsum("nid,njd->ij", Hn, Hn) / len(Hn)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
        im = viz.heatmap(axes[0], cos_matrix(F[3]), [str(a) for a in range(F.shape[1])], [str(a) for a in range(F.shape[1])],
                         f"anchor × anchor, FLAIR, {bank.pids[0]}", annotate=False)
        fig.colorbar(im, ax=axes[0])
        viz.heatmap(axes[1], S_mod, list(MODALITIES), list(MODALITIES), "modalitas × modalitas (rata-rata pasien)",
                    fmt="{:.2f}")
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ## Proyeksi PCA per modalitas
        Feature frozen backbone diproyeksikan ke 2 dimensi, diwarnai kelas. Belum ada training apa pun; ini hanya
        gambaran awal apakah kelas sudah sedikit terpisah di ruang feature.
    '''),
    C(r'''
        from sklearn.decomposition import PCA

        fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
        for i, m in enumerate(MODALITIES):
            pca = PCA(2).fit(H[:, i])
            Z = pca.transform(H[:, i])
            for cls in (1, 0):
                sel = y == cls
                axes[i].scatter(Z[sel, 0], Z[sel, 1], s=14, color=viz.CLASS_COLOR[cls], alpha=0.75,
                                edgecolor=viz.SURFACE, linewidth=0.5, label=viz.CLASS_LABEL[cls])
            axes[i].set_title(f"{m} (PC1+PC2: {pca.explained_variance_ratio_[:2].sum():.0%} varians)")
            axes[i].set_xticks([]); axes[i].set_yticks([])
        axes[0].legend(fontsize=8)
        plt.tight_layout(); plt.show()
    '''),
]

NOTEBOOKS = {
    "01_audit.ipynb": NB01,
    "02_preprocessing.ipynb": NB02,
    "03_splits.ipynb": NB03,
    "04_features.ipynb": NB04,
}
