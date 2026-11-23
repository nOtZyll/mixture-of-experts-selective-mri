"""Notebook 05-08: Tahap 2, TPE, Tahap 3, nilai operasional aturan keputusan (nested CV, per outer fold)."""
from nb_common import C, M, SETUP, SETUP_MD, params

NB05 = [
    M(r'''
        # 05 · Tahap 2 — spesialisasi expert
        **technical.md §6.1, §10.2.** Satu expert per modalitas di atas feature frozen backbone:

        `h_i (d)` → **adapter** `Linear(d, 256) + GELU` → `u_i (256)` → **expert head** `Linear(256, 2)` → logit `e_i`

        Weighted cross-entropy, AdamW lr 1e-3, batch 32, satu seed. **Tanpa early stopping.** Per outer fold:

        1. **Kurva**: tiap run inner (cv0–cv4) × modalitas dilatih sampai 100 epoch sambil merekam WCE inner fold
           eval-nya. Kurva kelima fold digabung (= loss rata-rata seluruh pasien dev), dihaluskan rata-rata
           bergerak 5 epoch, lalu epoch dengan loss terendah dipilih **per modalitas**.
        2. **Latih** run cv0–cv4 dan **final** (refit di seluruh dev) dengan jumlah epoch tetap itu.
        3. **Gerbang (matriks spesialisasi)** dari prediksi out-of-fold inner CV: expert modalitas *i* harus paling
           baik pada modalitasnya sendiri (`AUC[i, i] = max_j AUC[i, j]`).

        Expert lalu **dibekukan** dan dipakai bersama oleh semua metode Tahap 3 pada run yang sama.
    '''),
    SETUP_MD, SETUP, params(),
    C(r'''
        from src.data.datasets import FeatureBank
        from src.data.splits import load_splits
        from src.models.expert import Expert
        from src.train import epochs as ep
        from src.train import stage2_experts as s2

        show_source(Expert, s2.fit_expert, ep.choose_epochs)
    '''),
    M(r'''
        ## Training seluruh outer fold
        Cepat karena input berasal dari feature cache. Bagian yang sudah ada dilewati.
    '''),
    C(r'''
        splits = load_splits()
        bank = FeatureBank(BACKBONE, device, with_centers=False)
        specs = {o: s2.run_outer(bank, splits, BACKBONE, o) for o in OUTER_FOLDS}
    '''),
    M(r'''
        ## Kurva WCE inner CV dan epoch terpilih
        Garis tipis = kurva gabungan apa adanya, garis tebal = setelah dihaluskan, titik = epoch terpilih.
        Satu panel per modalitas, satu warna per outer fold.
    '''),
    C(r'''
        E = {o: load_json(paths.stage2_epochs_json(BACKBONE, o))["modalities"] for o in OUTER_FOLDS}
        fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
        for ax, m in zip(axes, MODALITIES):
            for o in OUTER_FOLDS:
                e = E[o][m]
                col = viz.PALETTE[o]
                ax.plot(e["pooled"], color=col, linewidth=0.7, alpha=0.5)
                ax.plot(e["smoothed"], color=col, linewidth=2, label=f"outer {o}: {e['epochs']} epoch")
                ax.scatter([e["index"]], [e["value"]], s=60, color=col, edgecolor=viz.SURFACE, linewidth=2, zorder=5)
            ax.set_title(m); ax.set_xlabel("epoch"); ax.legend(fontsize=7)
        axes[0].set_ylabel("WCE inner CV (gabungan)")
        plt.tight_layout(); plt.show()
        pd.DataFrame({o: {m: E[o][m]["epochs"] for m in MODALITIES} for o in OUTER_FOLDS}).rename_axis("modalitas") \
          .add_prefix("outer ")
    '''),
    M(r'''
        ## Matriks spesialisasi (gerbang sebelum Tahap 3)
        Baris = expert, kolom = feature modalitas yang diberikan, nilai = AUC out-of-fold inner CV. Diagonal tebal.
    '''),
    C(r'''
        xl, yl = [f"in {m}" for m in MODALITIES], [f"expert {m}" for m in MODALITIES]
        fig, axes = plt.subplots(1, len(OUTER_FOLDS), figsize=(4.2 * len(OUTER_FOLDS), 4.2))
        for ax, o in zip(axes, OUTER_FOLDS):
            sp_ = specs[o]
            viz.heatmap(ax, np.array(sp_["auc_matrix"]), xl, yl if o == 0 else [""] * 4,
                        f"outer {o}: {'LULUS' if sp_['passed'] else 'GAGAL'}", bold_diag=True, vmin=0.5, vmax=1.0)
        plt.tight_layout(); plt.show()
        display(pd.DataFrame({f"outer {o}": {m: specs[o]["margins"][m]["margin"] for m in MODALITIES}
                              for o in OUTER_FOLDS}).round(3).rename_axis("margin diagonal"))
        failed = [o for o in OUTER_FOLDS if not specs[o]["passed"]]
        md("**Gerbang lulus di seluruh outer fold.**" if not failed else
           f"**Gerbang GAGAL di outer fold {failed}.** Periksa margin dan IK sebelum Tahap 3.")
    '''),
]

NB06 = [
    M(r'''
        # 06 · Hyperparameter tuning (TPE + inner CV)
        **technical.md §11.** Optuna TPE untuk Tahap 3, satu seed, **per outer fold**. Tiap trial melatih 5 model
        (satu per inner fold) selama 60 epoch sambil merekam `L_val` inner fold eval-nya (rata-rata weighted
        cross-entropy atas **15 pola ketersediaan**). Objective = **minimum kurva `L_val` gabungan kelima fold yang
        dihaluskan**; epoch di titik itu disimpan sebagai bagian hyperparameter dan dipakai tetap untuk run inner dan
        refit (tidak ada early stopping per fold). Setelah tiap fold, objective sementara dilaporkan ke MedianPruner.
        Pasien uji outer fold tidak pernah dipakai.

        | Hyperparameter | Rentang | Skala |
        |---|---|---|
        | `lr_head` (learning rate fusion head) | 1e-5 – 1e-2 | log |
        | `lr_router` | 1e-4 – 1e-2 | log |
        | `weight_decay` | 1e-6 – 1e-2 | log |
        | `p_gate` (dropout router) | 0,0 – 0,5 | uniform |
        | `beta` (bobot entropy, hanya `proposed_entropy`) | 1e-4 – 1 | log |
        | `lambda_use` (bobot loss kegunaan expert, metode yang diusulkan) | 0,1 – 10 | log |
        | `tau_use` (temperatur target kegunaan) | 0,05 – 1 | log |
        | jumlah epoch | 1 – 60 (curriculum ≥ 21) | dari kurva |

        3 konfigurasi × 40 trial × 5 outer fold; trial pertama = nilai awal Tabel 3.5. Langkah terlama pipeline
        (perkiraan 4–6 jam di RTX 5090). Kalau terputus, jalankan ulang sel yang sama; study tersimpan di SQLite per
        outer fold. Alternatif: `python -m src.tune.tpe_search --backbone dinov2_vitb14`.
    '''),
    SETUP_MD, SETUP, params(),
    C(r'''
        import optuna
        from src.data.datasets import FeatureBank
        from src.data.splits import load_splits
        from src.train import stage3_routing as s3
        from src.train.stage2_experts import require_specialization
        from src.tune import tpe_search as tpe

        show_source(s3.sample_availability, s3.validation_loss, s3.inner_curves, tpe.run_search)
    '''),
    M(r'''
        ## 15 pola ketersediaan modalitas
    '''),
    C(r'''
        from src.common import PATTERNS
        from matplotlib.colors import ListedColormap

        P = np.array(PATTERNS)
        fig, ax = plt.subplots(figsize=(11, 2.6))
        ax.imshow(P.T, cmap=ListedColormap([viz.LIGHT, viz.PALETTE[0]]), aspect="auto")
        ax.set_yticks(range(4), MODALITIES); ax.set_xticks(range(len(P)), [str(i + 1) for i in range(len(P))])
        ax.set_xlabel("pola"); ax.grid(False); ax.set_title("Biru = modalitas tersedia (c_i = 1), abu = hilang")
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ## Target kegunaan cross-fit
        Target loss kegunaan `q_i ∝ p_i(y)^(1/τ)` membutuhkan probabilitas kelas sebenarnya dari tiap expert. Per run,
        pasien train run itu dibagi menjadi 5 inner fold (stratified). Untuk tiap fold dan modalitas, expert baru
        dilatih pada 4 fold lainnya selama jumlah epoch Tahap 2 terpilih outer fold itu, lalu memprediksi fold itu.
        Setiap pasien train mendapat logit dari expert yang tidak pernah melihatnya. Expert yang dipakai metode
        **tidak berubah**; logit ini hanya untuk target.

        Grafik: NLL kelas sebenarnya pada pasien train. Batang abu = expert Tahap 2 pada pasien train-nya sendiri
        (in-sample, terlalu optimistis), batang biru = cross-fit (yang dipakai). Titik = run.
    '''),
    C(r'''
        from src.train import usefulness_targets as ut

        show_source(ut.crossfit_logits)
        splits = load_splits()
        bank = FeatureBank(BACKBONE, device, with_centers=False)
        rows = []
        for o in OUTER_FOLDS:
            for run in ALL_RUNS:
                ut.build(bank, splits, BACKBONE, o, run)
                z = np.load(paths.usefulness_file(BACKBONE, o, run))
                y_tr = bank.y[bank.index(z["pids"].tolist())]
                for label, k in (("in-sample", "in_sample"), ("cross-fit", "logits")):
                    nll = ut.nll_true_class(torch.from_numpy(z[k]).to(device), y_tr)
                    rows.append({"outer": o, "run": run, "target": label, **dict(zip(MODALITIES, nll))})
        nll = pd.DataFrame(rows)

        x = np.arange(len(MODALITIES))
        fig, ax = plt.subplots(figsize=(9, 4.2))
        for k, (t, col) in enumerate(zip(["in-sample", "cross-fit"], [viz.MUTED, viz.PALETTE[0]])):
            v = nll[nll["target"] == t][list(MODALITIES)].to_numpy()
            pos = x + (k - 0.5) * 0.38
            ax.bar(pos, v.mean(0), width=0.36, color=col, label=t)
            ax.scatter(np.repeat(pos, len(v)), v.T.ravel(), s=6, color=viz.INK2, zorder=3)
        ax.set_xticks(x, MODALITIES); ax.set_ylabel("NLL kelas sebenarnya, pasien train"); ax.legend()
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ## Menjalankan pencarian
        Gerbang spesialisasi tiap outer fold dicek dulu. Bila gagal dan keputusannya tetap lanjut, set
        `IGNORE_GATE = True` dan catat alasannya.
    '''),
    C(r'''
        IGNORE_GATE = False
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        bank = FeatureBank(BACKBONE, device)
        for o in OUTER_FOLDS:
            if not IGNORE_GATE:
                require_specialization(BACKBONE, o)
            for config in CFG["tuning"]["configs"]:
                print(f"\n== outer {o} / {config} ==")
                tpe.run_search(bank, splits, BACKBONE, o, config, CFG["tuning"]["n_trials"])
    '''),
    M(r'''
        ## Riwayat pencarian
        Objective inner CV terbaik sejauh ini terhadap nomor trial, satu garis per outer fold.
    '''),
    C(r'''
        CONFIGS = CFG["tuning"]["configs"]
        fig, axes = plt.subplots(1, len(CONFIGS), figsize=(18, 4.4), sharey=True)
        rows = []
        for ax, config in zip(axes, CONFIGS):
            for o in OUTER_FOLDS:
                j = load_json(paths.tuning_json(BACKBONE, o, config))
                t = pd.DataFrame(j["trials"])
                val = t["value"].where(t["state"] == "COMPLETE")
                ax.plot(t["number"], val.cummin().ffill(), color=viz.PALETTE[o], label=f"outer {o}")
                rows.append({"outer": o, "konfigurasi": config, "L_cv": j["best_value"], "epoch": j["best_epochs"],
                             "di batas": j["best_at_cap"], "trial terbaik": j["best_trial"], "selesai": j["n_complete"],
                             "di-prune": j["n_pruned"], **j["best_params"]})
            ax.set_title(viz.METHOD_LABEL.get(config, config)); ax.set_xlabel("trial")
        axes[0].set_ylabel("L_cv terbaik sejauh ini"); axes[0].legend()
        plt.tight_layout(); plt.show()
        pd.DataFrame(rows).set_index(["konfigurasi", "outer"]).sort_index()
    '''),
]

NB07 = [
    M(r'''
        # 07 · Tahap 3 — training routing dan fusion
        **technical.md §6–§10.3, §11.5.** Expert Tahap 2 dibekukan; yang dilatih hanya bagian routing dan fusion.

        | Metode | Bobot dari mana | Expert yang dijalankan |
        |---|---|---|
        | Concatenation Fusion | tidak ada (concat `u_i`) | seluruh yang tersedia |
        | Post-Expert Gating | MLP atas feature expert + `c` (setelah expert jalan) | seluruh yang tersedia |
        | Static-Weight Gating | 4 parameter, sama untuk semua pasien | seluruh yang tersedia |
        | Single-Modality Baseline | — (expert T1c Tahap 2 apa adanya) | T1c |
        | **Metode yang diusulkan** | **router GateCNN membaca citra + `c`, sebelum expert jalan** | saat training: seluruh; saat inference: hasil aturan keputusan |

        Per outer fold dan run (cv0–cv4: out-of-fold inner CV; final: refit di seluruh dev), jumlah epoch tetap:
        metode yang di-tuning memakai hyperparameter + epoch terbaik TPE; Concatenation dan Static-Weight memakai
        `lr_head`, `lr_router`, `weight_decay` konfigurasi terpilih dan epoch dari kurva inner CV-nya sendiri.
        Konfigurasi anti-collapse (`proposed_entropy` atau `proposed_curriculum`) dipilih per outer fold dari
        objective inner CV. **Aturan keputusan tidak pernah dipakai saat training.**

        Router: 6 anchor tersebar di jendela 28 anchor (112 × 112, pooling rata-rata + maksimum), `lr_router` ≥ 1e-4,
        dan loss kegunaan expert `λ · H(q, w)` dengan target cross-fit (notebook 06).
    '''),
    SETUP_MD, SETUP, params(),
    C(r'''
        from src.data.datasets import FeatureBank
        from src.data.splits import get_run, load_splits
        from src.losses.curriculum import LinearPacing
        from src.models import methods
        from src.train import stage3_routing as s3
        from src.train.stage2_experts import require_specialization

        show_source(methods.Proposed)
    '''),
    C(r'''
        from src.data.images import load_patient_images
        from src.models.router import router_anchor_index, router_input

        pid0 = load_json(paths.splits_json())["outer"][0]["dev"][0]
        x0, _ = load_patient_images(pid0)
        r0 = router_input(torch.from_numpy(x0).unsqueeze(0))[0].numpy()
        idx = router_anchor_index(x0.shape[1]).tolist()
        fig, axes = plt.subplots(4, r0.shape[1], figsize=(2.4 * r0.shape[1], 10))
        for i, m in enumerate(MODALITIES):
            for j in range(r0.shape[1]):
                viz.show_slice(axes[i, j], r0[i, j], f"{m} · anchor {idx[j]}", vmin=-2.5, vmax=2.5)
        fig.suptitle(f"Input router untuk {pid0}: (4 modalitas, {r0.shape[1]} anchor, {r0.shape[2]}×{r0.shape[3]})")
        plt.tight_layout(); plt.show()
        from src.losses import usefulness
        show_source(usefulness.usefulness_target, usefulness.usefulness_loss)
    '''),
    M(r'''
        ## Dua mekanisme training
        **Modality dropout** (kiri): tiap langkah, tiap pasien kehilangan modalitas secara acak (`c_i ~ Bernoulli(0,5)`,
        minimal satu tersisa). **Curriculum** (kanan): porsi data train naik linear dari 30% (termudah) ke 100%
        pada epoch `E_c = 20`; epoch terpilih curriculum minimal setelah `E_c`.
    '''),
    C(r'''
        from matplotlib.colors import ListedColormap

        torch.manual_seed(0)
        c_demo = s3.sample_availability(24, CFG["stage3"]["modality_keep_prob"], "cpu").numpy()
        pacing = LinearPacing(torch.arange(100))
        ep_ = np.arange(40)
        fig, axes = plt.subplots(1, 2, figsize=(16, 3.8), gridspec_kw={"width_ratios": [1.7, 1]})
        axes[0].imshow(c_demo.T, cmap=ListedColormap([viz.LIGHT, viz.PALETTE[0]]), aspect="auto")
        axes[0].set_yticks(range(4), MODALITIES); axes[0].set_xlabel("pasien dalam satu batch"); axes[0].grid(False)
        axes[0].set_title("Modality dropout: biru = tersedia, abu = dijatuhkan")
        axes[1].plot(ep_, [pacing.fraction(e) for e in ep_], color=viz.PALETTE[5])
        axes[1].axvline(CFG["curriculum"]["E_c"], color=viz.MUTED, linestyle=":", linewidth=1)
        axes[1].set_xlabel("epoch"); axes[1].set_ylabel("porsi data train"); axes[1].set_ylim(0, 1.05)
        axes[1].set_title("Pacing curriculum")
        plt.tight_layout(); plt.show()
        show_source(s3.train_stage3)
    '''),
    M(r'''
        ## Training: kelima outer fold, run cv0–cv4 dan final
    '''),
    C(r'''
        IGNORE_GATE = False
        splits = load_splits()
        bank = FeatureBank(BACKBONE, device)
        for o in OUTER_FOLDS:
            if not IGNORE_GATE:
                require_specialization(BACKBONE, o)
            print(f"\n== outer {o} ==")
            for name in methods.TUNED_METHODS:
                s3.run_method(bank, splits, BACKBONE, o, name)
            s3.select_config(BACKBONE, o)
            for name in methods.UNTUNED_METHODS:
                s3.run_method(bank, splits, BACKBONE, o, name)
    '''),
    M(r'''
        ## Objective inner CV per metode dan konfigurasi terpilih
        `L_cv` = `L_val` gabungan inner CV (dihaluskan) pada epoch terpilih; lebih rendah = lebih baik.
    '''),
    C(r'''
        from src.models.checkpoints import load_stage3_meta
        rows = []
        for o in OUTER_FOLDS:
            for n in methods.STAGE3_METHODS:
                rows.append({"outer": o, "metode": viz.METHOD_LABEL[n], "L_cv": s3.cv_objective(BACKBONE, o, n),
                             "epoch": load_stage3_meta(BACKBONE, o, n, FINAL_RUN)["epochs"]})
        t = pd.DataFrame(rows)
        display(t.pivot(index="metode", columns="outer", values="L_cv").add_prefix("L_cv outer "))
        display(t.pivot(index="metode", columns="outer", values="epoch").add_prefix("epoch outer "))
        md("**Konfigurasi terpilih:** " + ", ".join(f"outer {o} → {load_json(paths.selection_json(BACKBONE, o))['selected']}"
                                                    for o in OUTER_FOLDS))
    '''),
    M(r'''
        ## Kurva `L_val` inner CV (outer fold 0)
        Metode yang di-tuning: kurva trial terbaik TPE; Concatenation dan Static-Weight: kurva run epoch-nya sendiri.
        Titik = epoch terpilih.
    '''),
    C(r'''
        o = 0
        fig, ax = plt.subplots(figsize=(11, 4.4))
        for name in methods.STAGE3_METHODS:
            if name in methods.TUNED_METHODS:
                j = load_json(paths.tuning_json(BACKBONE, o, name)); curve, e = j["best_curve"], j["best_epochs"]
            else:
                j = load_json(paths.stage3_epochs_json(BACKBONE, o, name)); curve, e = j["smoothed"], j["epochs"]
            ax.plot(curve, color=viz.METHOD_COLOR[name], label=viz.METHOD_LABEL[name])
            ax.scatter([e - 1], [curve[e - 1]], s=60, color=viz.METHOD_COLOR[name], edgecolor=viz.SURFACE,
                       linewidth=2, zorder=5)
        ax.axvline(CFG["curriculum"]["E_c"], color=viz.MUTED, linestyle=":", linewidth=1)
        ax.set_xlabel("epoch"); ax.set_ylabel("L_val inner CV (dihaluskan)"); ax.legend(fontsize=8)
        plt.tight_layout(); plt.show()
    '''),
    M(r'''
        ## Sekilas bobot routing (outer fold 0, inner fold cv0, keempat modalitas tersedia)
        Bobot yang hampir sama untuk semua pasien = router tidak adaptif; bobot yang selalu menumpuk di satu
        modalitas = collapse. Analisis lengkap di notebook 08 dan 10.
    '''),
    C(r'''
        from src.common import pattern_tensor
        from src.models.checkpoints import load_method

        names = ["proposed_entropy", "proposed_curriculum", "post_expert_gating", "static_weight_gating"]
        ev = bank.index(get_run(splits, 0, "cv0")["eval"])
        c_full = pattern_tensor((1, 1, 1, 1), len(ev), device)
        fig, axes = plt.subplots(1, len(names), figsize=(18, 3.8), sharey=True)
        for ax, name in zip(axes, names):
            m_, _ = load_method(BACKBONE, name, 0, "cv0", device)
            w = m_.predict(bank.h()[ev], bank.center[ev], c_full)["w"].cpu().numpy()
            bp = ax.boxplot([w[:, i] for i in range(4)], tick_labels=list(MODALITIES), patch_artist=True, widths=0.6)
            for patch, mo in zip(bp["boxes"], MODALITIES):
                patch.set_facecolor(viz.MOD_COLOR[mo]); patch.set_alpha(0.6)
            ax.set_title(viz.METHOD_LABEL[name])
        axes[0].set_ylabel("bobot w")
        plt.tight_layout(); plt.show()
    '''),
]

NB08 = [
    M(r'''
        # 08 · Prediksi inner CV dan nilai operasional aturan keputusan
        **technical.md §12.** Semua pemilihan di notebook ini memakai prediksi **out-of-fold inner CV**, terpisah untuk
        setiap outer fold; pasien uji belum disentuh.

        1. **Prediksi inner CV** semua metode dan seluruh grid aturan keputusan.
        2. **Nilai operasional** aturan keputusan per outer fold:

        | Aturan | Pilih | Lebih sedikit expert jika |
        |---|---|---|
        | **Top-p** (utama) | himpunan terkecil dengan jumlah bobot ≥ p | p lebih kecil |
        | Top-k | k bobot terbesar | k lebih kecil |
        | Threshold | semua dengan w_i ≥ τ (minimal satu) | τ lebih besar |

        Nilai terpilih = rata-rata jumlah expert terkecil yang AUC inner CV-nya (rata-rata 15 pola) tidak turun lebih
        dari **0,01** dari menjalankan seluruh expert (`p = 1`, `k = 4`, `τ = 0` = Pre-Execution Gating). Margin uji
        non-inferiority tetap 0,05.

        **Adaptivitas router** per outer fold: SD bobot antarpasien, porsi pasien yang pilihan modalitasnya berbeda,
        korelasi preferensi router dengan kegunaan expert pada pasien out-of-fold, dan Top-1 adaptif dibanding
        modalitas tunggal terbaik **lewat model yang sama**, dengan IK 95%.
    '''),
    SETUP_MD, SETUP, params(),
    M(r'''
        ## Ilustrasi pada bobot buatan
        `w = [0,50; 0,28; 0,14; 0,08]`. Biru = expert dijalankan, abu = dilewati.
    '''),
    C(r'''
        from src.inference import decision_rules as dr
        from src.models.fusion import masked_softmax

        w = torch.tensor([[0.50, 0.28, 0.14, 0.08]])
        c = torch.ones(1, 4)
        examples = [("top_p", 0.75), ("top_k", 2), ("threshold", 0.12)]
        fig, axes = plt.subplots(1, 4, figsize=(18, 3.9), sharey=True)
        for ax, (r, v) in zip(axes, examples):
            S = dr.select(r, w, c, v)[0].numpy()
            viz.weight_bars(ax, w[0].numpy(), S, f"{viz.RULE_LABEL[r]} = {v} → {int(S.sum())} expert")
            if r == "top_p":
                ax.plot(list(MODALITIES), np.cumsum(w[0].numpy()), color=viz.PALETTE[1], marker="o",
                        linewidth=1.5, label="jumlah kumulatif")
                ax.axhline(v, color=viz.PALETTE[1], linestyle="--", linewidth=1)
                ax.legend(fontsize=8, loc="center right")
            if r == "threshold":
                ax.axhline(v, color=viz.PALETTE[7], linestyle="--", linewidth=1)
        c_miss = torch.tensor([[1.0, 0.0, 1.0, 1.0]])
        w_miss = masked_softmax(torch.log(w), c_miss)
        S = dr.select("top_p", w_miss, c_miss, 0.75)[0].numpy()
        viz.weight_bars(axes[3], w_miss[0].numpy(), S, f"T1c hilang, Top-p = 0.75 → {int(S.sum())} expert")
        axes[0].set_ylabel("bobot routing w")
        plt.tight_layout(); plt.show()
        show_source(dr.top_p, dr.top_k, dr.threshold)
    '''),
    M(r'''
        ## 1. Prediksi out-of-fold inner CV
        Sebelum memprediksi, kode memeriksa bahwa `p = 1`, `k = 4`, `τ = 0` identik dengan menjalankan seluruh
        expert untuk ke-15 pola (§12.2).
    '''),
    C(r'''
        from src.eval import operating_point as op, predict as pr

        pr.main(["--backbone", BACKBONE, "--set", "inner"])
    '''),
    M(r'''
        ## 2. Nilai operasional per outer fold
        Satu panel per outer fold. Garis putus = seluruh expert; garis titik = batas −0,01.
    '''),
    C(r'''
        op.main(["--backbone", BACKBONE])
        RULES = list(viz.RULE_COLOR)
        ops = {o: load_json(paths.operating_points_json(BACKBONE, o)) for o in OUTER_FOLDS}
        fig, axes = plt.subplots(1, len(OUTER_FOLDS), figsize=(4.2 * len(OUTER_FOLDS), 4.2), sharey=True)
        rows = []
        for ax, o in zip(axes, OUTER_FOLDS):
            opj = ops[o]
            for r in RULES:
                cv_ = opj["curves"][r]
                i = cv_["values"].index(opj["chosen"][r])
                ax.plot(cv_["mean_experts"], cv_["auc"], color=viz.RULE_COLOR[r], marker=viz.RULE_MARKER[r],
                        markersize=3, linewidth=1.5, label=viz.RULE_LABEL[r])
                ax.scatter([cv_["mean_experts"][i]], [cv_["auc"][i]], s=110, color=viz.RULE_COLOR[r],
                           edgecolor=viz.SURFACE, linewidth=2, zorder=5)
                rows.append({"outer": o, "konfigurasi": opj["config"], "aturan": r, "nilai": opj["chosen"][r],
                             "AUC inner": cv_["auc"][i], "E|S| inner": cv_["mean_experts"][i],
                             "AUC acuan": opj["reference_auc"]})
            ax.axhline(opj["reference_auc"], color=viz.INK2, linestyle="--", linewidth=1)
            ax.axhline(opj["reference_auc"] - opj["margin"], color=viz.INK2, linestyle=":", linewidth=1)
            ax.set_title(f"outer {o} · {opj['config'].replace('proposed_', '')}"); ax.set_xlabel("E|S| (15 pola)")
        axes[0].set_ylabel("AUC inner CV (rata-rata 15 pola)"); axes[0].legend(fontsize=7)
        plt.tight_layout(); plt.show()
        display(pd.DataFrame(rows).set_index(["aturan", "outer"]).sort_index())
    '''),
    M(r'''
        ## 3. Adaptivitas router per outer fold
        Spearman ≈ 0 berarti preferensi router per pasien tidak menggeneralisasi ke pasien yang tidak dilihat.
        Selisih Top-1 − modalitas tetap yang IK-nya memuat 0 berarti pemilihan per pasien tidak lebih baik dari
        selalu memakai satu modalitas.
    '''),
    C(r'''
        ad = pd.DataFrame([{"outer": o, **{k: ops[o]["router_adaptivity"][k] for k in
                            ("sd_within", "frac_switch", "spearman_heldout", "auc_top1_full", "fixed_modality",
                             "auc_fixed", "diff_top1_fixed", "auc_dense_full")},
                            "IK bawah": ops[o]["router_adaptivity"]["diff_top1_fixed_ci"][0],
                            "IK atas": ops[o]["router_adaptivity"]["diff_top1_fixed_ci"][1]} for o in OUTER_FOLDS])
        display(ad.set_index("outer"))
        per_run = pd.concat([pd.DataFrame(ops[o]["router_adaptivity"]["per_run"]).assign(outer=o) for o in OUTER_FOLDS])
        per_run.set_index(["outer", "run"])
    '''),
    M(r'''
        ## Contoh nyata: tiga pasien out-of-fold (outer fold 0, inner fold cv0)
        Pasien dengan bobot paling terpusat, sedang, dan paling merata.
    '''),
    C(r'''
        from src.common import pattern_tensor
        from src.data.datasets import FeatureBank
        from src.data.splits import get_run, load_splits
        from src.models.checkpoints import load_method

        chosen = ops[0]["chosen"]
        bank = FeatureBank(BACKBONE, device)
        r = get_run(load_splits(), 0, "cv0")
        ev = bank.index(r["eval"])
        method, _ = load_method(BACKBONE, "proposed", 0, "cv0", device)
        c_full = pattern_tensor((1, 1, 1, 1), len(ev), device)
        with torch.no_grad():
            wv = method.route(bank.center[ev], c_full)
        ent = -(wv * wv.clamp_min(1e-12).log()).sum(-1)
        order = ent.argsort()
        picks = [int(order[0]), int(order[len(order) // 2]), int(order[-1])]
        fig, axes = plt.subplots(3, 3, figsize=(15, 9.5), sharey=True)
        for row, i in enumerate(picks):
            for col, rule in enumerate(RULES):
                S = dr.select(rule, wv[i:i + 1], c_full[i:i + 1], chosen[rule])[0].cpu().numpy()
                viz.weight_bars(axes[row, col], wv[i].cpu().numpy(), S,
                                f"{r['eval'][i]} · {viz.RULE_LABEL[rule]} = {chosen[rule]} → {int(S.sum())} expert")
        plt.tight_layout(); plt.show()
    '''),
]

NOTEBOOKS = {
    "05_stage2_experts.ipynb": NB05,
    "06_tuning.ipynb": NB06,
    "07_stage3_routing.ipynb": NB07,
    "08_decision_rules.ipynb": NB08,
}
