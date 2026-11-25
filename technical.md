# technical.md — Spesifikasi Implementasi

Diperbarui 13 Oktober 2026. Versi sebelumnya (24 September 2026) diarsipkan di `Plan/arsip/technical_2026-09-24.md`.

**Desain evaluasi direvisi 13 Oktober 2026** (§5, §22 butir 27–30): holdout train/val/test sekali di awal, 5-fold CV di train untuk seluruh pemilihan, satu seed training, dan DINOv2 + LoRA per modalitas sebagai kandidat backbone utama yang dipilih lewat CV. Bab 3 proposal dan `context.md` §10 perlu disesuaikan.

## Cara membaca dokumen ini

**Acuan utama adalah proposal**, yaitu `Revisi Proposal/Draft Revisi Proposal_Muhammad Fazil Irvan Putra.docx` (versi 12 Oktober 2026). Urutan otoritasnya:

```text
proposal  >  context.md (desain dan batas klaim)  >  technical.md (detail implementasi)
```

Kalau technical.md bertentangan dengan proposal, proposal yang menang dan technical.md yang diperbaiki.

Setiap keputusan diberi tanda asal:

| Tanda | Arti | Boleh diubah? |
|---|---|---|
| `[P 3.3.x]`, `[P Pers. 2.y]` | Tertulis di proposal, subbab atau persamaan yang disebut | Tidak, kecuali proposal ikut direvisi |
| `[K]` | Keputusan implementasi yang **tidak tertulis** di proposal, diperlukan supaya kode dapat ditulis | Ya, setelah dikonfirmasi penulis; dicatat di §22 |
| `[L]` | Di luar proposal awal: DINOv2 + LoRA per modalitas (kandidat backbone utama, dipilih lewat CV, §18.2) | Perlu revisi proposal |

Bahasa kode: Python 3.14, PyTorch 2.11 + CUDA 12.8, torchvision 0.26, nibabel 5.4, scikit-learn 1.8, Optuna 4.9, NumPy 2.4 `[P Tabel 3.2]`. Perangkat: RTX 5090 32 GB, Ryzen 7 9800X3D, RAM 48 GB, Windows 11 `[P Tabel 3.2]`. Seluruh training, evaluasi, dan pengukuran biaya dijalankan di perangkat yang sama `[P 3.2]`.

---

## 0. Ringkasan alur

Urutan ini mengikuti Gambar 3.2 proposal `[P 3.3]`, dengan desain evaluasi yang direvisi (§5).

```text
1. Audit data dan preprocessing      →  cache/img/      (citra 2.5D, 224×224)
2. Data splitting                    →  splits/folds.json  (holdout train/val/test + 5-fold CV di train)
3. Tahap 1: ekstraksi feature        →  cache/feat/     (frozen backbone, sekali saja)
4. Tahap 2: spesialisasi expert      →  4 expert per run (cv0–cv4, final); frozen dan LoRA per modalitas
5. Hyperparameter tuning (TPE)       →  per backbone, objective rata-rata L_val 5 fold CV
6. Tahap 3: training routing+fusion  →  checkpoint per metode per run
7. Pemilihan dari CV out-of-fold     →  konfigurasi anti-collapse, backbone utama, nilai aturan keputusan
8. Inference pada test holdout       →  sekali, model final backbone terpilih
9. Evaluasi, biaya, statistik, diagnostik, sensitivity analysis
```

Test holdout tidak disentuh sampai langkah 8, dan hanya oleh backbone utama terpilih serta backbone sensitivity.

---

## 1. Notasi dan konstanta

| Simbol / nama | Nilai | Keterangan |
|---|---|---|
| Urutan modalitas | `[T1, T1c, T2, FLAIR]`, indeks 0–3 | Dipakai di seluruh tensor dan vektor `c` `[K]` |
| `M` | 4 | Jumlah modalitas dan jumlah expert |
| `c` | `(c_T1, c_T1c, c_T2, c_FLAIR)`, `c_i ∈ {0,1}` | Vektor ketersediaan `[P Pers. 2.17]` |
| Anchor slice | 24, jarak 3 slice | `[K]`, proposal awal 16 `[P 3.3.1]`; diubah setelah cek cakupan tumor (§3.1) |
| Ukuran citra | 224 × 224 | Keputusan struktural `[P 3.3.5]` |
| `d` | 768 (DINOv2 ViT-B/14), 512 (ResNet-34) | Dimensi feature backbone |
| `d_a` | 256 | Dimensi output adapter `[K]` |
| Kelas | 0 = derajat WHO 2–3, 1 = derajat WHO 4 | `[P Tabel 3.1]` |
| `T` (temperature) | 1,0, tetap | `[P 3.3.4.2, Pers. 2.19]` |
| Modality dropout | `c_i ~ Bernoulli(0,5)` | `[P 3.3.5, Pers. 2.20]` |
| Margin non-inferiority `δ` | 0,05 pada skala AUC | `[P 3.3.7]` |
| Seed data splitting | 42 | Satu nilai tetap `[K angka]` |
| Seed Optuna | 2026 | Satu nilai tetap `[K angka]` |
| Seed training | 0 (satu seed) | `[K]`, proposal awal 0, 1, 2; diubah dengan desain evaluasi baru (§5) |
| Seed bootstrap | 7 | `[K angka]` |

Notasi feature yang dipakai di seluruh dokumen:

```text
x_i^(k)   citra 2.5D modalitas i pada anchor k        (3, 224, 224)
f(·)      frozen backbone                              [P Pers. 2.13]
h_i       feature modalitas i untuk satu pasien        R^d
u_i       feature expert i = a_i(h_i)                  R^256
e_i       logit expert i  = g_i(u_i)                   R^2      [P Pers. 2.14]
w         bobot routing                                R^4
S         himpunan expert yang dijalankan
```

---

## 2. Data dan audit `[P 3.2, 3.3.1]`

### 2.1 Sumber

UCSF-PDGM dari The Cancer Imaging Archive. Metadata utama `UCSF-PDGM-metadata_v5.csv`. Empat modalitas yang dipakai: T1, T1c, T2, FLAIR. Tujuh sekuens lain tidak dipakai `[P 3.2]`.

Berkas citra yang dipakai adalah versi koreksi bias-field, `{ID}_{T1|T1c|T2|FLAIR}_bias.nii.gz` `[K]`. Kolom `ID` di metadata memakai tiga digit (`UCSF-PDGM-004`) sedangkan nama folder memakai empat digit (`UCSF-PDGM-0004`); keduanya diseragamkan ke empat digit saat audit.

### 2.2 Jumlah pasien

Studi follow-up (ID mengandung `_FU`) dikeluarkan, lalu jumlah pasien dihitung ulang dari metadata `[P 3.2]`.

**Jangan menulis angka 501 atau 495 secara hard-coded di kode.** Semua `N` dihitung dari manifest. Hasil hitungan di laporan progres sebelumnya: 495 pasien, derajat 2/3/4 = 56/43/396, kelas 0 : kelas 1 = 99 : 396, IDH mutan 103. Angka ini dipakai hanya sebagai pemeriksaan silang.

### 2.3 Label

```python
y = 0 if who_grade in (2, 3) else 1        # derajat 4
```

Status IDH hanya untuk subgroup analysis, bukan input dan bukan target `[P Tabel 3.1]`.

### 2.4 Audit

Kriteria lulus ditetapkan sebelum audit dijalankan `[P 3.3.1]`. Urutan dan kriterianya:

| # | Pemeriksaan | Kriteria lulus |
|---|---|---|
| 1 | Muat keempat modalitas 5 pasien pertama dengan nibabel | Tidak ada error baca |
| 2 | Saring `_FU`, hitung `N`, sebaran derajat, sebaran IDH | Angka tercatat; cocok dengan §2.2 atau selisihnya terjelaskan |
| 3 | Kelengkapan empat modalitas per pasien | Pasien lengkap masuk analisis utama; yang tidak lengkap dicatat, tidak dihapus |
| 4 | Nama berkas konsisten pada rilis yang dipakai | Pola sufiks tercatat (contoh: `_T1c_bias`) |
| 5 | Setiap ID citra cocok dengan tepat satu baris metadata | 0 ID tanpa pasangan |
| 6 | Orientasi, voxel spacing, rentang intensitas pada ≥ 10 pasien | Tercatat; anomali dilaporkan |
| 7 | Brain mask identik di keempat modalitas | Dice antarmodalitas ≥ 0,999 |

Output: `data/manifest.csv` dengan kolom `pid, grade, y, idh, path_T1, path_T1c, path_T2, path_FLAIR, complete`.

**Hasil audit 13 Oktober 2026.** N = 495, seluruhnya lengkap. Butir 7: 492 pasien Dice ≥ 0,999; tiga pasien di bawah ambang, diperiksa dan dicatat sebagai anomali (tetap masuk analisis):

| Pasien | Dice min | Penyebab |
|---|---|---|
| UCSF-PDGM-0016 | 0,254 | `T1_bias` tidak di-skull-strip (seluruh volume bukan nol); `T1` mentah dan tiga modalitas lain normal |
| UCSF-PDGM-0435 | 0,989 | Mask T2/FLAIR berbeda sekitar 1% voxel di tepi otak dari T1/T1c, juga pada berkas mentah |
| UCSF-PDGM-0455 | 0,990 | Mask keempat modalitas berbeda sekitar 1% voxel di tepi otak, juga pada berkas mentah |

Ketiganya ditangani oleh common brain mask (irisan keempat modalitas, §3): latar `T1_bias` pasien 0016 terpotong karena bernilai nol di tiga modalitas lain. Daftar anomali disimpan di `configs/base.yaml` (`audit.mask_known_anomalies`); pasien lain dengan Dice < 0,999 tetap membuat butir 7 gagal. Lihat §22 butir 25.

---

## 3. Preprocessing `[P 3.3.1, Pers. 2.1–2.3]`

Registrasi dan skull-stripping sudah dikerjakan penyedia dan tidak diulang `[P 3.2]`. Dijalankan per pasien, sekali, lalu disimpan.

**Langkah 1 — orientasi RAS+.**

```python
img = nib.as_closest_canonical(nib.load(path))
vol = img.get_fdata(dtype=np.float32)            # sumbu ke-3 = aksial
```

**Langkah 2 — normalisasi intensitas**, per pasien dan per modalitas, hanya di dalam brain mask.

```python
mask = (T1 != 0) & (T1c != 0) & (T2 != 0) & (FLAIR != 0)   # common brain mask
lo, hi = np.percentile(vol[mask], [1, 99])
vol = np.clip(vol, lo, hi)
vol = (vol - vol[mask].mean()) / (vol[mask].std() + 1e-8)  # Pers. 2.1–2.2
vol[~mask] = 0
```

Statistik dihitung per pasien, tidak pernah dari seluruh dataset.

**Langkah 3 — pemilihan slice.** Hanya dari brain mask, tidak dari modalitas tertentu.

```python
area = mask.sum(axis=(0, 1))                      # luas per slice aksial
z_c = int(area.argmax())
z_lo, z_hi = nonzero_range(area)                  # slice otak pertama dan terakhir
anchors = [np.clip(z_c + 3*j, z_lo + 1, z_hi - 1) for j in range(-14, 14)]   # 28 anchor (§3.1, §22 butir 46)
```

**Langkah 4 — input 2.5D.** Setiap anchor menjadi triplet tiga channel `[P Pers. 2.3]`:

```python
x_k = np.stack([vol[:, :, k-1], vol[:, :, k], vol[:, :, k+1]])   # (3, H, W)
```

**Langkah 5 — crop dan resize ke 224 × 224** `[K]`. Proposal menetapkan ukuran 224 × 224 tetapi tidak menyebut caranya.

```text
bbox  = bounding box in-plane dari gabungan mask pada seluruh slice yang dipakai
bbox  diperluas 5% tiap sisi, lalu dijadikan bujur sangkar (sisi pendek diperpanjang)
bagian di luar volume diisi 0
resize bilinear (antialias) ke 224 × 224
bbox yang sama dipakai untuk keempat modalitas dan seluruh slice pasien itu
```

**Tidak ada normalisasi ImageNet** setelah Z-Score `[K]`. Nilai Z-Score sudah berada di rentang yang mirip dengan input ternormalisasi yang diharapkan DINOv2, dan normalisasi kedua akan mengubah skala secara tidak konsisten antarmodalitas.

**Tidak ada data augmentation** `[K]`. Proposal tidak menyebutnya, dan feature disimpan sekali di cache sehingga augmentasi tidak dapat diterapkan.

**Input router.** Slice pusat `z_c` dari keempat modalitas, dengan crop yang sama: tensor `(4, 224, 224)` `[P 3.3.4.2]`.

**Output** per pasien, float16:

```text
cache/img/{pid}.npz
  x       (4, 24, 3, 224, 224)   modalitas × anchor × channel × H × W
  center  (4, 224, 224)          input router
```

### 3.1 Cek cakupan tumor dan perubahan 16 → 24 anchor `[K]`

Anchor dipilih dari brain mask tanpa melihat letak tumor, sehingga perlu dicek apakah tumor benar-benar berada pada slice yang dilihat expert (gabungan triplet `k−1, k, k+1`). Dengan jarak 3, triplet bersambung tanpa celah: 16 anchor = 48 slice berurutan, 24 anchor = 72 slice. Segmentasi tumor penyedia dipakai **hanya** untuk cek ini, tidak pernah sebagai input. Wilayah: **lesi** = label > 0 (termasuk edema), **core** = label 1 + 4, **enhancing** = label 4. Kode: `src/data/lesion_check.py`, hasil `outputs/preprocess/tumor_slice_coverage.csv`, visual di notebook 02.

**Temuan (13 Oktober 2026), konfigurasi proposal awal 16 anchor × jarak 3:**

| Wilayah | Pasien | Tidak terlihat sama sekali | Median voxel terlihat | Slice tumor terbesar terlihat |
|---|---|---|---|---|
| Lesi | 495 | 14 (2,8%) | 73% | 76% pasien |
| Core | 424 | 30 (7,1%) | 82% | 74% pasien |
| Enhancing | 420 | 31 (7,4%) | 80% | 73% pasien |

- 10% pasien hanya terlihat < 23% lesinya. Median rentang lesi 63 slice, lebih panjang dari jendela 48 slice.
- Median pusat tumor 8 slice di atas `z_c`; core yang keluar jendela: 246 ke atas, 133 ke bawah.
- Yang terlewat tidak merata antarkelas. Lesi tidak terlihat: derajat 2 5/56 (8,9%), derajat 3 2/43 (4,7%), derajat 4 7/396 (1,8%). Pasien kelas 0 yang terlewat akan diklasifikasikan dari jaringan otak normal.
- 71 pasien tidak memiliki label core; seluruhnya derajat 2–3 (tumor non-enhancing), bukan kesalahan data.

**Perbandingan konfigurasi** (pasien yang tumornya sama sekali tidak terlihat):

| Konfigurasi | Lesi | Core | Median voxel core terlihat |
|---|---|---|---|
| 16 × 3 (proposal awal) | 14 | 30 | 82% |
| 16 × 2 | 26 | 57 | 55% |
| 16 × 4 (ada celah antartriplet) | 8 | 16 | 73% |
| **24 × 3 (dipakai)** | **4** | **8** | **99,9%** |
| 32 × 2 | 7 | 14 | 98% |

**Keputusan penulis (13 Oktober 2026): 24 anchor × jarak 3.** Pemilihan slice tetap hanya dari brain mask; yang berubah hanya jumlah anchor. Konsekuensi: backbone memproses 1,5× lebih banyak citra per modalitas (96 citra per pasien), berlaku sama untuk semua metode sehingga perbandingan biaya antarmetode tetap adil. Ini menyimpang dari proposal (16 anchor, `[P 3.3.1]`); Bab 3 proposal perlu direvisi dan alasannya ditulis terbuka. Cek ini memakai segmentasi seluruh pasien, termasuk yang kelak menjadi test set; letak tumor bukan label target, tetapi penggunaannya untuk memilih konfigurasi dicatat di sini. Kode cek dipertahankan dan tetap menghitung konfigurasi 16 × 3 sebagai pembanding. Lihat §22 butir 26.

**Pembaruan 19 November 2026: 28 anchor × jarak 3** (§22 butir 46). EDA notebook 01b menunjukkan bahwa median core terlihat 99,9% pada 24 × 3 menyembunyikan pasien di ujung sebaran: persentil 10 porsi voxel core terlihat hanya 0,47. Dengan 28 × 3 (84 slice berurutan) angka itu naik menjadi 0,74, lesi tidak terlihat 4 → 3 pasien, core 8 → 4. Biaya backbone naik sekitar 17% (112 citra per pasien), sama untuk semua metode. Bagian di bawah yang menyebut 24 × 3 adalah catatan keputusan 13 Oktober; angka terbaru ada di notebook 02 dan 01b.

**Sisa yang tidak tertangkap dengan 24 × 3.** Lesi sama sekali tidak terlihat pada 4 pasien (0,8%), core pada 8 pasien:

| Pasien | Derajat | Letak | Jarak dari jendela | Keterangan |
|---|---|---|---|---|
| 0066 | 4 | bawah (batang otak / serebelum, z 13–45) | 22 slice | lesi dan core tidak terlihat |
| 0415 | 4 | atas (verteks) | 14 slice | lesi dan core tidak terlihat |
| 0255 | 2 | atas | 11 slice | lesi tidak terlihat (tanpa label core) |
| 0247 | 2 | atas | 1 slice | lesi tidak terlihat (tanpa label core) |
| 0243 | 3 | atas | 4 slice | core tidak terlihat; lesi terlihat sebagian |
| 0260 | 2 | atas | 1 slice | core tidak terlihat (180 voxel); lesi terlihat sebagian |
| 0335, 0341 | 4 | atas | 1–2 slice | core tidak terlihat; lesi terlihat sebagian |
| 0441 | 3 | atas | — | core hanya 5 voxel; lesi terlihat |
| 0521 | 4 | atas | 11 slice | core tidak terlihat |

**Anchor tidak ditambah lagi** (keputusan penulis 13 Oktober 2026). Alasannya: (1) menangkap tumor infratentorial seperti 0066 sekaligus tumor verteks memerlukan jendela sepanjang hampir seluruh otak (±50 anchor), dua kali biaya 24 anchor demi < 1% pasien; (2) menambah anchor dengan jarak lebih rapat tidak membantu (32 × 2: 7 lesi dan 14 core terlewat), yang menentukan adalah panjang jendela; (3) menyebar anchor merata ke seluruh otak menangkap tumor di ujung, tetapi menurunkan porsi anchor bertumor pada mayoritas pasien, sehingga rata-rata feature melemah, sedangkan 24 × 3 sudah memperlihatkan median 99,9% voxel core; (4) memusatkan anchor pada tumor tidak diperbolehkan karena berarti memakai tumor mask sebagai input. Pasien-pasien ini dilaporkan sebagai keterbatasan pemilihan slice berbasis brain mask, dan ditandai pada analisis kualitatif (§17) untuk memisahkan kesalahan akibat slice dari kesalahan router.

---

## 4. Tahap 1 — ekstraksi feature `[P 3.3.2, Pers. 2.13]`

```python
backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").cuda().eval()
for p in backbone.parameters():
    p.requires_grad_(False)
assert sum(p.numel() for p in backbone.parameters() if p.requires_grad) == 0

with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    feat = backbone(x)            # (B, 768) = token CLS setelah layer norm terakhir
```

Satu backbone dipakai bersama oleh keempat modalitas `[P 3.3.2]`.

**Output:** `cache/feat/dinov2_vitb14/{pid}.npy` berbentuk `(4, 28, 768)`, float16.

**Agregasi 28 anchor menjadi satu feature pasien** `[K]`. Proposal tidak menyebutnya. Dipakai rata-rata:

```python
h_i = feat[i].float().mean(dim=0)          # (768,)
```

Agregasi dilakukan di dalam model, bukan di cache, supaya cache tetap menyimpan 24 feature. Rata-rata dipilih karena tidak menambah parameter dan tidak menambah mekanisme pembobotan kedua di samping router, sehingga router tetap satu-satunya sumber bobot adaptif.

**Feature cache hanya untuk training dan evaluasi performa.** Dilarang dipakai untuk pengukuran biaya (§14) `[P 3.3.2]`.

---

## 5. Data splitting `[K]`, menggantikan `[P 3.3.3]`

Split **sekali** di awal, lalu 5-fold CV **hanya di train**:

```python
trval, test = train_test_split(pids, test_size=0.20, stratify=y, random_state=42)
train, val  = train_test_split(trval, test_size=0.20, stratify=y_trval, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(train, y_train)
```

| Set | Porsi | ±Pasien | Dipakai untuk |
|---|---|---|---|
| train | 64% | 316 | 5-fold CV: TPE, gerbang spesialisasi, konfigurasi anti-collapse, backbone, nilai operasional |
| val | 16% | 80 | early stopping model final |
| test | 20% | 99 (±20 kelas 0) | evaluasi akhir, **sekali** |

Setiap training disebut **run**:

| Run | Train | Early stopping | Prediksi |
|---|---|---|---|
| `cv0`–`cv4` | train tanpa fold k | fold k | fold k (out-of-fold) |
| `final` | seluruh train | val | test |

Disimpan di `splits/folds.json`. Pemeriksaan wajib (§20): train/val/test saling lepas dan lengkap; tiap pasien train tepat sekali menjadi out-of-fold; test tidak pernah masuk training atau early stopping run mana pun; satu pasien = seluruh slice-nya.

| Seed | Mengatur | Berubah? |
|---|---|---|
| Data splitting (42) | Holdout dan fold CV | Tidak |
| Optuna (2026) | Nilai hyperparameter yang dicoba | Tidak |
| Training (0) | Inisialisasi, urutan data, modality dropout, dropout router | Tidak (satu seed) |

**Alasan perubahan** (keputusan penulis 13 Oktober 2026). Pemilihan dari prediksi out-of-fold ±316 pasien jauh lebih stabil daripada validation set ±80 pasien (±16 kelas 0) per fold; biaya cukup rendah sehingga backbone dengan LoRA dapat dibandingkan secara sah. **Konsekuensi:** test hanya ±99 pasien sehingga IK AUC lebar dan uji non-inferiority dengan margin 0,05 dapat tidak meyakinkan; hasil tergantung satu split; tanpa beberapa seed, ketidakpastian dilaporkan sebagai IK bootstrap. Hasil CV out-of-fold dilaporkan sebagai bukti pendukung.

---

## 6. Komponen model

### 6.1 Expert `[P 3.3.4.1, Pers. 2.14]`

Satu expert per modalitas, di atas backbone bersama.

```python
class Expert(nn.Module):
    def __init__(self, d, d_a=256):
        self.adapter = nn.Sequential(nn.Linear(d, d_a), nn.GELU())   # a_i
        self.head    = nn.Linear(d_a, 2)                             # g_i
    def forward(self, h):              # h: (B, d)
        u = self.adapter(h)            # feature expert u_i
        return u, self.head(u)         # (u_i, e_i)
```

Ukuran `d_a = 256` dan aktivasi GELU `[K]`.

### 6.2 Availability masking dan softmax `[P Pers. 2.17–2.19]`

```python
s = s.masked_fill(c == 0, float("-inf"))     # modalitas tidak tersedia
w = torch.softmax(s / T, dim=-1)              # T = 1.0, tidak pernah dicari
```

`c` selalu memuat minimal satu modalitas, jadi softmax tidak pernah menerima seluruh `-inf`. Bobot modalitas yang tidak tersedia bernilai tepat 0, baik saat training maupun inference.

### 6.3 Router (GateCNN) `[P 3.3.4.2]`

Router membaca citra, **bukan feature backbone**, supaya bobot dapat dihitung tanpa menjalankan backbone satu kali pun.

**Versi 2 (14 Oktober 2026), dipakai sekarang** `[K]`:

```text
input   6 anchor tersebar merata di jendela 28 anchor (indeks 0, 5, 11, 16, 22, 27), channel tengah (slice k),
        avg-pool 2× → (B, 4, 6, 112, 112) = 24 channel; channel modalitas yang tidak tersedia diisi 0
blok 1  Conv 3×3 stride 2, 24 → 32    → GroupNorm(8) → GELU       56×56
blok 2  Conv 3×3 stride 2, 32 → 64    → GroupNorm(8) → GELU       28×28
blok 3  Conv 3×3 stride 2, 64 → 128   → GroupNorm(8) → GELU       14×14
blok 4  Conv 3×3 stride 2, 128 → 128  → GroupNorm(8) → GELU        7×7
        global average pooling ‖ global max pooling               256
        concat dengan c                                           260
MLP     Linear 260 → 128 → GELU → Dropout(p_gate) → Linear 128 → 4
        availability masking (§6.2) → softmax(T = 1.0) → w
```

Input router dibentuk dengan fungsi yang sama (`router_input`) untuk cache training (`cache/router_input.npz`) dan untuk jalur end-to-end; pada pengukuran biaya hanya slice anchor router yang dipindahkan ke GPU untuk routing, dan biayanya ikut terhitung.

**Versi 1 (putaran pertama, 13–14 Oktober 2026)**: input slice pusat `(B, 4, 224, 224)`, global average pooling saja. Hasilnya, bobot router hampir konstan antarpasien (SD dalam satu run ≤ 0,004), sehingga Top-p memilih modalitas yang sama untuk semua pasien. Penyebab yang diduga: slice pusat berisi lesi pada ±82% pasien dan core pada ±64% (§3.1); GroupNorm diikuti average pooling meredam variasi antarpasien; TPE memilih `lr_router` ≈ 1e-5; tidak ada sinyal pelatihan yang langsung menyuruh router menilai kegunaan modalitas. Lihat §22 butir 31–34.

Group normalization dipakai karena tidak bergantung pada ukuran batch, sehingga bobot satu pasien tidak dipengaruhi pasien lain dan perilakunya sama antara training dan pengukuran pada batch berukuran satu `[P 3.3.4.2]`. Jumlah blok, jumlah channel, dan jumlah grup `[K]`.

Router tidak berbagi bobot dengan expert mana pun `[P 3.3.4.2]`.

### 6.4 Fusion head `[P Pers. 2.27–2.28, Tabel 3.4]`

```python
w_tilde = w_S / w_S.sum(dim=-1, keepdim=True)        # Pers. 2.27, hanya i ∈ S
u_fus   = (w_tilde.unsqueeze(-1) * u_S).sum(dim=1)    # Pers. 2.28
logits  = fusion_head(u_fus)                          # nn.Linear(256, 2)
```

`h_i` pada Persamaan (2.28) ditafsirkan sebagai **feature expert** `u_i = a_i(h_i)`, sesuai keterangan proposal "hi adalah feature dari expert ke-i" `[K tafsiran]`. Fusion head adalah "komponen fusion" yang dilatih pada Tahap 3 `[P Tabel 3.4]`.

---

## 7. Metode yang diusulkan `[P 3.3.4.2]`

Tidak diberi nama khusus. Di kode disebut `proposed`.

### 7.1 Saat training: seluruh expert yang tersedia dijalankan

```python
w = router(center, c)                        # §6.3
u = [experts[i](h[:, i])[0] for i in range(4)]   # expert frozen, feature dari cache
S = c.bool()                                 # seluruh modalitas tersedia
logits = fuse(w, u, S)                       # §6.4
```

Aturan keputusan **tidak pernah** dipakai saat training `[P 3.3.4.2]`. Satu checkpoint yang sama dipakai untuk semua nilai aturan keputusan tanpa training ulang.

### 7.2 Saat inference: hanya expert terpilih yang dijalankan

```text
1. router membaca center slice + c         → w            (belum ada expert yang jalan)
2. aturan keputusan (§12) pada w           → S
3. untuk setiap i ∈ S saja:
      28 anchor slice modalitas i → backbone → rata-rata → adapter → u_i
4. normalisasi ulang bobot di S, fusion    → probabilitas kelas
```

Untuk setiap modalitas yang **tidak** masuk `S`, seluruh jalurnya dilewati: pemindahan slice ke GPU, forward pass backbone pada 28 anchor slice, adapter, dan expert head `[P 3.3.4.2]`. Router tetap dijalankan dan biayanya selalu dihitung.

### 7.3 Pre-Execution Gating tidak lagi menjadi metode tersendiri

Metode yang diusulkan dengan `p = 1,0` (atau `k = 4`, atau threshold `0`) menjalankan seluruh expert yang tersedia, dan itulah Pre-Execution Gating. Tidak perlu model atau checkpoint terpisah. Diagnostik router diambil dari router metode yang diusulkan.

### 7.4 Dua konfigurasi anti-collapse `[P 3.3.5]`

Metode yang diusulkan dilatih dalam dua konfigurasi, dan satu dipilih per backbone lewat CV (§11.5):

| Konfigurasi | Loss Tahap 3 |
|---|---|
| `proposed_entropy` | `L_WCE + β · H̄` (§9.2) |
| `proposed_curriculum` | `L_WCE`, urutan data mudah ke sulit (§9.3) |

---

## 8. Metode pembanding `[P 3.3.4.3, Tabel 3.3]`

Seluruh metode memakai backbone, expert Tahap 2, data, dan prosedur training yang sama. Yang berbeda hanya letak dan bentuk router `[P 3.3.4]`.

| Metode | Bobot | Expert yang dijalankan | Dilatih pada Tahap 3 |
|---|---|---|---|
| Concatenation Fusion | Tidak ada | Seluruh yang tersedia | Concat head |
| Post-Expert Gating | Dari feature expert + `c` | Seluruh yang tersedia | Gate MLP + fusion head |
| Static-Weight Gating | 4 parameter, sama untuk semua pasien | Seluruh yang tersedia | Vektor `a` + fusion head |
| Single-Modality Baseline | Tidak ada | Expert T1c | Tidak ada |
| Metode yang diusulkan | Dari citra + `c`, sebelum expert | Hasil aturan keputusan | Router + fusion head |

**Concatenation Fusion** `[P Pers. 2.15]`:

```python
u_cat  = torch.cat([u_i * c[:, i:i+1] for i in range(4)], dim=-1)   # (B, 1024), 0 jika hilang
logits = concat_head(u_cat)                                          # nn.Linear(1024, 2)
```

**Post-Expert Gating** `[P 3.3.4.3]`. Gate dihitung setelah seluruh expert yang tersedia dijalankan:

```python
z = torch.cat([u_cat, c.float()], dim=-1)                 # (B, 1028)
s = gate_mlp(z)          # Linear 1028→128 → GELU → Dropout(p_gate) → Linear 128→4
w = softmax_masked(s, c) # §6.2
logits = fuse(w, u, S=c.bool())                           # §6.4
```

**Static-Weight Gating** `[P 3.3.4.3]`:

```python
a = nn.Parameter(torch.zeros(4))                           # tidak bergantung input
w = softmax_masked(a.expand(B, 4), c)
logits = fuse(w, u, S=c.bool())
```

**Single-Modality Baseline** `[P 3.3.4.3]`: prediksi langsung dari expert T1c hasil Tahap 2, tanpa Tahap 3.

```python
_, e_T1c = experts[1](h[:, 1])
prob = torch.softmax(e_T1c, dim=-1)
```

Hanya dievaluasi pada pola ketersediaan yang memuat T1c (8 dari 15 pola).

**Tidak dijadikan pembanding:** pendekatan yang mengisi modalitas hilang lalu menjalankan seluruh expert `[P 3.3.4.3]`. Tidak ada kode untuk ini.

---

## 9. Loss function

### 9.1 Weighted cross-entropy `[P Pers. 2.33]`

Dipakai di Tahap 2 dan Tahap 3, untuk seluruh metode.

```python
n_c = np.bincount(y[train_idx], minlength=2)       # dihitung dari train set fold itu
class_w = torch.tensor(len(train_idx) / (2 * n_c))  # berbanding terbalik dengan jumlah sampel
loss = F.cross_entropy(logits, y, weight=class_w)
```

### 9.2 Konfigurasi entropy `[P Pers. 2.30, 2.31, 2.35]`

```python
def entropy_per_patient(w, c, eps=1e-12):          # Pers. 2.30, hanya modalitas tersedia
    return -(w * torch.log(w.clamp_min(eps)) * c).sum(dim=-1)

H_bar = entropy_per_patient(w, c).mean()           # Pers. 2.31, rata-rata per pasien
loss  = L_WCE + beta * H_bar                       # Pers. 2.35 dengan α = 0
```

Tiga hal yang harus persis seperti ini:

1. **Bentuknya `H̄`**, yaitu rata-rata entropy tiap pasien, **bukan** `H(w̄)` (entropy dari rata-rata bobot).
2. **Tandanya positif.** Entropy diminimalkan untuk "mendorong router memilih expert sesedikit mungkin" `[P 2.8.3, mengutip Q. Huang dkk., 2024]`.
3. **Tanpa load balancing**, `α = 0` `[P 3.3.5]`.

`H(w̄)` tetap dihitung, tetapi hanya sebagai diagnostik collapse (§16). Lihat juga catatan risiko di §22 butir 1.

### 9.3 Konfigurasi curriculum learning `[P 3.3.5]`, rincian `[K]`

Proposal mendefinisikan curriculum learning sebagai training dengan urutan data dari contoh mudah ke contoh sulit (Soviany dkk., 2022), tetapi tidak menyebut ukuran kesulitan maupun jadwalnya. Rincian berikut diperlukan untuk kode:

```python
# skor kesulitan tiap pasien train, dari expert Tahap 2 yang sudah frozen (fold dan seed yang sama)
with torch.no_grad():
    ce_i = [F.cross_entropy(experts[i](h[:, i])[1], y, reduction="none") for i in range(4)]
difficulty = torch.stack(ce_i).mean(dim=0)          # rata-rata CE keempat expert
order = difficulty.argsort()                        # mudah → sulit

# pacing linear: porsi data yang boleh dipakai pada epoch e
lam0, E_c = 0.3, 20
frac = min(1.0, lam0 + (1 - lam0) * e / E_c)
pool = order[: ceil(frac * len(order))]             # batch diambil acak dari pool
```

- `β = 0` pada konfigurasi ini.
- Skor kesulitan hanya dari train set; validation dan test tidak pernah dipakai.
- Early stopping baru aktif setelah epoch `E_c`, karena sebelum itu model belum melihat seluruh data.
- `lam0 = 0,3` dan `E_c = 20` tetap, tidak dicari, sesuai Tabel 3.5 yang tidak memuat parameter curriculum.

### 9.4 Supervisi kegunaan expert untuk router (versi 2) `[K]`

Hanya untuk metode yang diusulkan (kedua konfigurasi), ditambahkan ke loss §9.2 / §9.3:

```python
# expert Tahap 2 frozen; p_i(y) = probabilitas kelas sebenarnya menurut expert i
q = softmax(log p_i(y) / tau_use)   pada modalitas tersedia, 0 pada yang hilang
loss = loss + lambda_use * mean_b( -Σ_i q_i · log w_i )
```

Router belajar menilai kegunaan tiap modalitas **sebelum** expert dijalankan, sesuai prinsip metode. Target memakai label sehingga hanya ada saat training; saat inference router hanya membaca citra dan `c`. `lambda_use` dan `tau_use` dicari oleh TPE (§11.2). Post-Expert Gating dan Static-Weight Gating tidak memakai loss ini.

**Asal `p_i(y)`: cross-fit (versi 3, 3 November 2026).** Pada v2, `p_i(y)` diambil dari expert Tahap 2 pada pasien train yang dipakai melatih expert itu sendiri. Hasilnya, router menghafal expert mana yang paling cocok dengan data train: Spearman dalam-run antara log bobot relatif dan keunggulan relatif expert ±0,9 pada pasien train, tetapi 0,05–0,21 pada pasien out-of-fold (frozen, putaran kedua). Pada LoRA, router lebih banyak memilih T2 di cv0 dan cv1 karena expert T2 nyaris hafal data train (AUC train 1,000), padahal T1c lebih baik pada pasien yang tidak dilihat. Versi 3 (`src/train/usefulness_targets.py`, `stage3.usefulness_target: crossfit`):

```text
per run: pasien train run itu -> 5 inner fold stratified (seed split)
  per inner fold k, per modalitas i:
    expert baru (adapter + head, optimizer Tahap 2) dilatih pada 4 inner fold lain
    jumlah epoch TETAP = best_epoch + 1 expert Tahap 2 run itu (tanpa early stopping)
    logit expert itu pada inner fold k disimpan
-> outputs/checkpoints/{backbone}/usefulness/{run}.npz, tiap pasien train tepat satu logit per modalitas
```

Label pasien inner fold tidak dipakai sama sekali untuk memprediksinya (tes `test_usefulness_crossfit`). Expert yang dijalankan metode saat training fusion dan saat inference tetap expert Tahap 2; logit cross-fit hanya untuk target. Jumlah epoch berasal dari early stopping Tahap 2 pada validasi run itu (fold k atau val holdout), bukan dari pasien train. Keterbatasan: pada `dinov2_lora` hanya head yang di-cross-fit, sedangkan feature LoRA run itu sudah dilatih pada pasien yang sama; LoRA tidak dilatih ulang per inner fold (120 training LoRA). Pemilihan backbone tetap sah karena memakai `L_val` pada fold yang tidak dilihat.

---

## 10. Training `[P 3.3.5, Tabel 3.4]`

### 10.1 Komponen yang dilatih per tahap

| Komponen | Tahap 1 | Tahap 2 | Tahap 3 |
|---|---|---|---|
| Backbone (bobot dasar) | Frozen | Frozen (cache) | Frozen (cache) |
| LoRA per modalitas (varian `dinov2_lora`) | — | Dilatih | Frozen (cache ulang) |
| Adapter dan expert head | — | Dilatih | Frozen |
| Router / gate / vektor `a` | — | — | Dilatih |
| Fusion head / concat head | — | — | Dilatih |
| Modality dropout | — | Tidak | Ya |

### 10.2 Tahap 2 — spesialisasi expert

Per run (cv0–cv4, final), per modalitas, satu seed. Hasilnya dipakai bersama oleh seluruh metode pada run itu. Varian LoRA: §18.2.

```text
input        h_i (rata-rata 24 feature cache modalitas i)
loss         weighted cross-entropy (§9.1)
optimizer    AdamW, lr = 1e-3, weight decay = 1e-4                       [K, lihat §11.2]
batch        32 pasien                                                   [K]
epoch        maksimum 100, early stopping pada validation WCE, patience 10   [P]
checkpoint   bobot dengan validation loss terendah                       [P]
```

**Matriks spesialisasi** (gerbang sebelum Tahap 3) `[P 3.3.5]`. Dihitung dari prediksi **out-of-fold** 5-fold CV (seluruh pasien train), bukan test:

```text
AUC[i, j] = AUC expert i (adapter_i + head_i) yang diberi feature modalitas j
lulus jika untuk setiap baris i:  AUC[i, i] = max_j AUC[i, j]
```

Satu matriks per backbone dari prediksi out-of-fold gabungan. Kalau tidak lulus, Tahap 3 tidak dijalankan sebelum penyebabnya diperiksa. Dilaporkan juga: rata-rata diagonal dan luar diagonal, margin tiap baris dengan IK 95% bootstrap, matriks per fold, dan tampilan per kolom (pendukung, pasca-hoc).

**Catatan percobaan 13 Oktober 2026 (desain lama, per fold).** Dengan feature frozen DINOv2 dan 24 anchor, gerbang per baris gagal di 2 dari 5 fold; empat dari lima pelanggaran berada di dalam IK bootstrap (validation ±80 pasien), satu (FLAIR fold 3, margin −0,113) nyata. Dengan 16 anchor tengah, 4 dari 5 fold lulus; tambahan anchor menaikkan AUC lintas modalitas (luar diagonal 0,725 → 0,758) lebih dari diagonal (0,848 → 0,864). Dibaca per kolom, expert modalitas *j* tetap terbaik untuk data modalitas *j* pada 19 dari 20 kasus. Temuan ini menjadi alasan desain CV out-of-fold dan kandidat LoRA.

### 10.3 Tahap 3 — routing dan fusion

Per metode, per run, satu seed.

```text
dibekukan    backbone (cache), adapter, expert head
modality     c_i ~ Bernoulli(0.5) independen per pasien per langkah;
dropout      sampling diulang jika seluruh c_i = 0                            [P Pers. 2.20]
             channel router dan u_i milik modalitas yang dijatuhkan diisi 0
optimizer    AdamW, dua kelompok parameter:                                   [P + K]
               router / gate MLP / vektor a  → lr_router
               fusion head / concat head     → lr_head
             weight decay yang sama untuk keduanya
             learning rate konstan, tanpa scheduler                           [K]
batch        32 pasien                                                        [K]
epoch        maksimum 100, patience 10                                        [P]
```

**Validation loss untuk early stopping** `[K]`. Proposal menetapkan weighted cross-entropy pada validation set, tetapi model ini harus melayani 15 pola ketersediaan. Karena itu:

```text
L_val = rata-rata WCE set early stopping run itu atas 15 pola ketersediaan,
        dengan seluruh expert yang tersedia dijalankan (tanpa aturan keputusan)
```

Nilai ini deterministik, tidak bergantung pada sampling modality dropout, dan murah dihitung karena feature berasal dari cache.

### 10.4 Determinisme

```python
torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.benchmark = False
```

---

## 11. Hyperparameter tuning `[P 3.3.5, Tabel 3.5]`

### 11.1 Ruang lingkup

```text
yang dicari     Post-Expert Gating, proposed_entropy, proposed_curriculum
di mana         Tahap 3 saja, dengan modality dropout aktif
per             backbone  →  3 konfigurasi per backbone (dinov2_vitb14, dinov2_lora, resnet34)
evaluasi trial  5 model (run cv0–cv4), objective = rata-rata L_val 5 fold
seed training   0
data            train holdout saja (val dan test tidak pernah dipakai)
```

Yang **tidak pernah** dilakukan: memakai val atau test holdout, mencari ulang per pola ketersediaan, atau per nilai aturan keputusan.

### 11.2 Search space dan pemetaannya ke kode

| Hyperparameter (Tabel 3.5) | Rentang | Skala | Nilai awal | Di kode |
|---|---|---|---|---|
| Learning rate expert | 1e-5 – 1e-2 | log | 1e-3 | `lr_head`, kelompok fusion head `[K]` |
| Learning rate router | **1e-4** – 1e-2 (v2; v1: 1e-5 – 1e-2) | log | 1e-3 | `lr_router` |
| Weight decay | 1e-6 – 1e-2 | log | 1e-4 | `weight_decay` |
| Dropout pada gate | 0,0 – 0,5 | uniform | 0,3 | `p_gate` |
| Bobot entropy regularizer | 1e-4 – 1 | log | 0,01 | `beta`, hanya `proposed_entropy` |
| Bobot loss kegunaan expert (v2) `[K]` | 0,1 – 10 | log | 1,0 | `lambda_use`, metode yang diusulkan |
| Temperatur target kegunaan (v2) `[K]` | 0,05 – 1 | log | 0,25 | `tau_use`, metode yang diusulkan |

**Catatan pemetaan `[K]`:** adapter dan expert head berstatus frozen di Tahap 3, sedangkan pencarian hanya berjalan di Tahap 3. "Learning rate expert" karena itu dipetakan ke learning rate fusion head, yaitu bagian klasifikasi yang dilatih di Tahap 3. Tahap 2 memakai nilai awal tabel (1e-3, weight decay 1e-4) dan tidak dicari, supaya expert tetap identik untuk seluruh metode pada fold yang sama. Lihat §22 butir 2.

Nilai awal dimasukkan sebagai trial pertama:

```python
study.enqueue_trial({"lr_head": 1e-3, "lr_router": 1e-3, "weight_decay": 1e-4,
                     "p_gate": 0.3, "beta": 0.01})
```

### 11.3 Yang tidak masuk pencarian

| Item | Alasan |
|---|---|
| Temperature `T = 1,0` | Tuning akan menurunkannya sampai sebaran mendekati one-hot, dan pengaruh `p` pada Top-p tidak dapat dipisahkan dari pengaruh `T` `[P 3.3.4.2]` |
| `p`, `k`, threshold | Hanya berlaku saat inference, dipilih di §12 `[P 3.3.5]` |
| 28 anchor, 224 × 224 | Keputusan struktural `[P 3.3.5]`; jumlah anchor ditetapkan di §3.1 dan §22 butir 46, tidak dicari |
| Hyperparameter Tahap 2 | Expert harus identik antarmetode `[K]` |
| `lam0`, `E_c` curriculum | Tabel 3.5 tidak memuatnya `[K]` |

### 11.4 Objective, sampler, pruner `[K]`

```python
sampler = optuna.samplers.TPESampler(seed=2026)
pruner  = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
study   = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
study.optimize(objective, n_trials=40)

# di dalam objective: satu langkah = satu fold CV
for k, run in enumerate(["cv0", ..., "cv4"]):
    vals.append(best_L_val(run))                  # L_val dari §10.3
    trial.report(mean(vals), k)
    if trial.should_prune(): raise optuna.TrialPruned()
return mean(vals)
```

Objective-nya **meminimalkan rata-rata `L_val` 5 fold CV**, bukan memaksimalkan AUC. Loss lebih stabil daripada AUC pada fold berisi ±13 pasien kelas 0 `[P 3.3.5]`.

Simpan: `outputs/tuning/{backbone}/{config}.json` (parameter terbaik, nilai objective, jumlah trial yang di-prune). Study Optuna disimpan di `outputs/tuning/{backbone}/optuna.db` supaya pencarian yang terputus dapat dilanjutkan.

### 11.5 Training final dan pemilihan konfigurasi

1. Parameter terbaik TPE dikunci per backbone per konfigurasi.
2. Tiap metode dilatih ulang pada run cv0–cv4 (prediksi out-of-fold) dan run final (train holdout, early stopping di val holdout).
3. **Pemilihan konfigurasi anti-collapse** `[K]`: per backbone, `proposed_entropy` atau `proposed_curriculum` yang rata-rata `L_val` 5 fold CV-nya lebih rendah menjadi "metode yang diusulkan". Kedua konfigurasi tetap dilaporkan sebagai ablasi untuk RQ1.
4. Concatenation Fusion dan Static-Weight Gating memakai `lr_head`, `lr_router`, dan `weight_decay` dari konfigurasi terpilih `[P 3.3.5]`. `p_gate` tidak berlaku bagi keduanya karena tidak memiliki MLP.
5. Single-Modality Baseline tidak memakai hyperparameter Tahap 3. Lihat §22 butir 3.
6. **Pemilihan backbone utama** `[K]`: antara `dinov2_vitb14` (frozen) dan `dinov2_lora`, yang rata-rata `L_val` 5 fold CV konfigurasi terpilihnya lebih rendah. AUC out-of-fold dilaporkan sebagai informasi. Disimpan di `outputs/selection/backbone.json` sebelum test disentuh; hanya backbone terpilih dan ResNet-34 (sensitivity) yang dievaluasi pada test.

---

## 12. Aturan keputusan `[P 3.3.6, Pers. 2.24–2.27]`

Hanya untuk metode yang diusulkan, hanya saat inference, pada bobot `w` dari checkpoint yang sama. Semua aturan bekerja pada himpunan modalitas tersedia `A = {i : c_i = 1}`.

```python
def top_p(w, c, p, eps=1e-6):                       # Pers. 2.26, aturan utama
    w = w.masked_fill(c == 0, -1.0)                 # modalitas hilang tidak pernah terpilih
    order = w.argsort(descending=True)
    cum = w.gather(-1, order).clamp_min(0).cumsum(-1)
    m = (cum < p - eps).sum(-1) + 1                 # himpunan terkecil dengan Σ ≥ p
    m = torch.minimum(m, c.sum(-1))                 # tidak melebihi jumlah tersedia
    return mask_from_order(order, m)

def top_k(w, c, k):                                 # Pers. 2.24
    return top_p_like_select(w, c, m=torch.clamp(c.sum(-1), max=k))

def threshold(w, c, tau):                           # Pers. 2.25
    S = (w >= tau) & c.bool()
    S[S.sum(-1) == 0, w.argmax(-1)] = True          # penjaga himpunan kosong   [K]
    return S
```

Tiga detail yang wajib ada di kode:

- **Toleransi numerik pada Top-p.** Pada `p = 1,0`, jumlah kumulatif dapat bernilai 0,9999999. Tanpa `eps`, kode akan menambahkan modalitas berbobot 0 yang justru tidak tersedia.
- **Penjaga threshold** `[K]`. Untuk `τ > 0,25`, himpunan dapat kosong (contoh `w = [0,3; 0,3; 0,2; 0,2]`, `τ = 0,4`). Expert berbobot terbesar tetap dijalankan.
- **Top-k dibatasi jumlah modalitas tersedia.**

### 12.1 Grid

| Aturan | Nilai | Sumber |
|---|---|---|
| Top-p | 0,05; 0,10; …; 1,00 | Rentang `[P]`, langkah 0,05 `[K]` |
| Top-k | 1, 2, 3, 4 | `[P]` |
| Threshold | 0,00; 0,01; …; 0,50 | `[P]` |

### 12.2 Pemeriksaan kebenaran implementasi `[P 3.3.6]`

Pada `p = 1,0`, `k = 4`, dan threshold `0`, ketiga aturan harus memberi probabilitas yang identik dengan menjalankan seluruh expert yang tersedia, untuk ke-15 pola:

```python
assert torch.allclose(prob_rule, prob_dense, atol=1e-5)
```

Dijalankan sebagai tes otomatis dan juga sebagai assertion di awal setiap evaluasi.

### 12.3 Pemilihan nilai operasional `[P 3.3.6]`

Per aturan, per backbone, dari prediksi **out-of-fold** konfigurasi terpilih (seluruh pasien train):

```text
untuk setiap nilai v di grid:
    AUC_cv(v)  = rata-rata atas 15 pola dari AUC prediksi out-of-fold gabungan
    E|S|_cv(v) = rata-rata atas 15 pola dari rata-rata jumlah expert
acuan          = nilai yang setara menjalankan seluruh expert (p = 1,0)
pilih          v dengan E|S|_cv terkecil  yang memenuhi  AUC_cv(v) ≥ AUC_cv(acuan) − 0,01   (v2; v1: 0,05)
jika seri      ambil yang AUC_cv-nya lebih tinggi
```

Satu nilai per aturan, berlaku untuk model final dan seluruh 15 pola. Disimpan di `outputs/operating_points/{backbone}.json` **sebelum** test set dievaluasi.

Arah parameternya berlawanan: pada Top-p, `p` lebih kecil berarti lebih sedikit expert; pada threshold, nilai lebih besar berarti lebih sedikit expert `[P 3.3.6]`.

Kurva lengkap tetap dilaporkan: AUC terhadap rata-rata jumlah expert, satu garis per aturan, pada sumbu yang sama.

---

## 13. Evaluasi performa `[P 3.3.7, Pers. 2.38–2.43]`

### 13.1 Metrik

| Metrik | Implementasi |
|---|---|
| AUC (utama) | `roc_auc_score(y, prob[:, 1])` |
| Precision dan recall | Per kelas, `precision_recall_fscore_support` |
| Macro F1 | `f1_score(average="macro")` |
| Balanced accuracy | `balanced_accuracy_score` |

Label prediksi untuk precision, recall, F1, dan balanced accuracy memakai ambang `prob[:, 1] ≥ 0,5` `[K]`. Ambang tetap dipilih karena weighted cross-entropy sudah mengimbangi kelas, sedangkan ambang yang dioptimasi pada validation set tidak stabil dengan ±16 pasien kelas 0.

**Tidak dipakai:** ECE, Brier score, dan AUPRC. Calibration metrics dicabut pembimbing, dan AUPRC tidak termasuk metrik di proposal.

### 13.2 Agregasi

```text
hasil utama     prediksi model final pada test holdout (±99 pasien)
hasil pendukung prediksi out-of-fold 5-fold CV (±316 pasien train)
setiap metrik   nilai titik; AUC disertai IK 95% bootstrap (2000 resample pasien)
rata-rata pola  metrik per pola lalu dirata-ratakan; IK dari resample pasien yang sama untuk seluruh pola
```

Satu seed, sehingga tidak ada rata-rata ± SD antar-seed. Pada set CV, baris metode yang diusulkan pada nilai operasional sedikit optimistis karena nilai itu dipilih dari data yang sama.

### 13.3 Lima belas pola ketersediaan

```python
patterns = [c for c in itertools.product([0, 1], repeat=4) if sum(c) > 0]   # 15 pola
```

Setiap pola dievaluasi dengan checkpoint, hyperparameter, dan nilai aturan keputusan yang sama. Yang berubah hanya `c` yang diberikan saat inference `[P 3.3.7]`. Modalitas yang dihilangkan diisi 0 pada input router dan tidak dijalankan.

Dilaporkan per pola, sebagai rata-rata 15 pola, dan pada kondisi lengkap (keempat modalitas).

### 13.4 Performa tiap expert (RQ2)

AUC tiap expert Tahap 2 pada modalitasnya sendiri, pada test holdout (utama) dan out-of-fold CV (pendukung) `[P 3.3.7]`.

---

## 14. Biaya komputasi `[P 3.3.7, Pers. 2.29, 2.47]`

### 14.1 Batas pengukuran

```text
mulai     citra 2.5D hasil preprocessing sudah dimuat di RAM (CPU), belum di GPU
          pindahkan center slice → router → aturan keputusan
          pindahkan HANYA 28 anchor slice modalitas terpilih → backbone → rata-rata → adapter
          → fusion → probabilitas kembali ke CPU
selesai   torch.cuda.synchronize() setelah probabilitas tersedia di CPU
```

`[K]` Proposal menyebut pengukuran "dari pembacaan citra sampai prediksi". Pembacaan berkas NIfTI dan preprocessing tidak dimasukkan karena identik untuk semua metode, dikerjakan sekali sebelumnya, dan waktu baca disk menambah variasi yang tidak berhubungan dengan metode. Pemindahan slice ke GPU dimasukkan, karena bagian itu ikut dilewati untuk expert yang tidak terpilih.

**Feature cache dilarang** di seluruh jalur pengukuran `[P 3.3.2]`. Kalau latency diukur dari cache, forward pass backbone tidak pernah terjadi untuk expert mana pun, sehingga penghematan yang sesungguhnya tidak terukur. Dijaga oleh tes impor (§20).

### 14.2 Besaran

| Besaran | Cara |
|---|---|
| Rata-rata jumlah expert `E[|S|]` | Pers. (2.29), dari prediksi test, per pola |
| Latency batch 1 | Pasien test holdout, satu per iterasi; 20 iterasi warmup dibuang, 100 iterasi diukur; median dan IQR |
| Latency batched | Batch 16 pasien `[K]`; untuk tiap expert, kumpulkan pasien yang memilihnya lalu jalankan backbone sebagai satu sub-batch |
| Throughput | Pers. (2.47): `N / T` untuk seluruh pasien test holdout |
| Overhead router | Waktu router saja, dengan cara yang sama |
| FLOPs | `torch.utils.flop_counter.FlopCounterMode` per pasien, pelengkap wall-clock time |

Biaya router selalu dihitung, termasuk pada konfigurasi yang tidak melewati satu expert pun `[P 3.3.7]`.

Diukur untuk: metode yang diusulkan pada nilai operasional ketiga aturan dan pada `p = 1,0`, Post-Expert Gating, Concatenation Fusion, Static-Weight Gating, dan Single-Modality Baseline. Kondisi utama adalah keempat modalitas tersedia; ke-15 pola juga diukur. Checkpoint yang dipakai model final backbone utama `[K]`. Bila backbone utama adalah LoRA, tiap expert memakai salinan DINOv2 yang sudah digabung dengan LoRA modalitasnya (`W + skala · B A`). Seluruh metode memakai bf16 autocast yang sama.

---

## 15. Analisis statistik `[P 3.3.7, Pers. 2.44–2.46]`

Perbandingan utama: metode yang diusulkan (nilai operasional Top-p) terhadap Concatenation Fusion, Post-Expert Gating, dan Static-Weight Gating, **pada test holdout**.

```python
rng = np.random.default_rng(7)
idx = rng.integers(0, N, size=(10_000, N))           # pasien sebagai unit resampling
deltas = auc(y[idx], pA[idx]) - auc(y[idx], pB[idx])
lo, hi = np.percentile(deltas, [2.5, 97.5])
non_inferior = lo > -0.05                              # Pers. 2.44, δ = 0,05
```

Kondisi utama: keempat modalitas tersedia; rata-rata 15 pola sebagai pendukung `[K]`. Top-k dan threshold eksploratif. Uji yang sama pada prediksi out-of-fold CV dilaporkan sebagai pendukung. Dengan ±99 pasien test, IK selisih AUC dapat lebih lebar dari margin; itu dilaporkan apa adanya.

---

## 16. Diagnostik router `[P 3.3.7, Pers. 2.30–2.31]`

Untuk RQ1. Dihitung pada prediksi test holdout (utama) dan out-of-fold CV (pendukung).

| Diagnostik | Rumus |
|---|---|
| Entropy per pasien ternormalisasi | `H̄ / ln 4` |
| Entropy rata-rata bobot ternormalisasi | `H(w̄) / ln 4`; nilai rendah berarti collapse |
| Variasi bobot antarpasien | standard deviation `w_i` tiap modalitas |
| Keselarasan bobot dan kemampuan expert | Spearman antara `w_i` dan `margin_i = p_i(y) − p_i(1−y)` |
| Rata-rata bobot per pola ketersediaan | `mean(w)` untuk setiap pola |
| Sebaran jumlah expert | histogram `|S|` pada nilai operasional |

`margin_i` memakai label sebenarnya, jadi diagnostik ini bersifat pasca-hoc, tidak tersedia saat inference.

Dihitung untuk kedua konfigurasi metode yang diusulkan, Post-Expert Gating, dan Static-Weight Gating (variasi antarpasiennya nol karena dirancang demikian).

---

## 17. Subgroup dan analisis kualitatif `[P 3.3.7]`

**Subgroup:** seluruh metrik §13 dihitung terpisah untuk IDH mutan dan IDH wildtype. Perbandingan langsung antarsubgroup tidak dilakukan karena komposisi kelasnya berbeda.

**Pasien untuk analisis kualitatif** dipilih dengan kriteria yang ditetapkan sebelum hasil diperoleh:

1. selisih probabilitas kelas 1 terbesar antara metode yang diusulkan dan Post-Expert Gating,
2. 5% prediksi terburuk metode yang diusulkan, diukur dari probabilitas kelas sebenarnya yang paling rendah.

Setiap pasien ditandai bila tumornya tidak terlihat oleh anchor (§3.1), dan dilaporkan posisinya di antara seluruh prediksi (`qualitative_tumor_not_seen.csv`). Penanda ini pasca-hoc dari segmentasi tumor dan tidak pernah dipakai model; tujuannya memisahkan kesalahan akibat pemilihan slice dari kesalahan router.

---

## 18. Sensitivity analysis

ResNet-34 tidak boleh mengubah fokus utama; yang diuji hanya apakah **arah kesimpulan** mengenai aturan keputusan tetap sama. LoRA (§18.2) dihapus pada 5 November 2026 (§22 butir 41); bagian §18.2 hanya catatan riwayat.

**Pelaksanaan (23 November 2026).** Salinan notebook 04–11 dan 13 dengan `BACKBONE = "resnet34"` dibuat oleh `python tools/build_notebooks.py --backbone resnet34` di `notebooks/sensitivity_resnet34/`, sehingga notebook backbone utama tidak tertimpa. Nested CV, split, dan prosedur pemilihan sama persis dengan DINOv2; notebook 12 membandingkan kedua backbone.

### 18.1 ResNet-34 frozen `[P 3.3.7]`

```python
net = torchvision.models.resnet34(weights="IMAGENET1K_V1")
net.fc = nn.Identity()            # output 512, setelah global average pooling
```

Input sama dengan DINOv2 (tanpa normalisasi ImageNet, §3). Seluruh pipeline diulang, termasuk TPE dengan 5-fold CV, karena biayanya kecil di atas feature cache. Test dievaluasi untuk ResNet-34 sebagai sensitivity. Yang dilaporkan: matriks spesialisasi, evaluasi 15 pola, kurva aturan keputusan, dan biaya komputasi.

### 18.2 DINOv2 + LoRA per modalitas `[L]`, kandidat backbone utama

**Status (revisi 13 Oktober 2026).** Pada backbone frozen, bagian yang khusus per modalitas hanya adapter satu lapis, sehingga expert sebagian dapat saling menggantikan (AUC luar diagonal tinggi, §10.2). LoRA per modalitas memberi tiap expert ekstraksi feature miliknya sendiri. Varian ini (`dinov2_lora`) kini **dibandingkan dengan frozen lewat CV** dan yang lebih baik menjadi backbone utama (§11.5 butir 6). Ini menyimpang dari Batasan Penelitian butir 4 proposal (backbone frozen); proposal perlu direvisi.

**Rancangan:**

```text
lokasi LoRA   blocks[0..11].attn.qkv, hanya bagian output q dan v
rank          r = 8, alpha = 16, skala = alpha / r = 2
inisialisasi  A: Kaiming uniform, B: nol  → awal training identik dengan frozen
jumlah        satu set LoRA terpisah untuk setiap modalitas; bobot dasar DINOv2 tetap frozen dan dipakai bersama
```

Bobot dasar tetap dipakai bersama, sedangkan setiap expert hanya mendapat tambahan low-rank miliknya sendiri. Jadi keempat modalitas tidak bercampur di bobot bersama.

```python
class LoRAQV(nn.Module):              # membungkus nn.Linear(768, 2304) bernama qkv
    def forward(self, x):
        out = self.qkv(x)                                      # bobot dasar, frozen
        dq = self.B_q(self.A_q(x)) * self.scale
        dv = self.B_v(self.A_v(x)) * self.scale
        return out + torch.cat([dq, torch.zeros_like(dq), dv], dim=-1)
```

**Prosedur:**

1. **Tahap 2 dengan LoRA** (`src/train/stage2_lora.py`). Per run (cv0–cv4, final) dan per modalitas, LoRA modalitas `i` dilatih bersama adapter dan expert head-nya. Backbone dijalankan pada setiap langkah karena feature berubah selama training. Learning rate LoRA `1e-4`, adapter dan head `1e-3`, weight decay `1e-4`, 8 pasien per langkah (4 per forward, gradient accumulation; 24 anchor per pasien), bf16 autocast, early stopping seperti Tahap 2.
2. **Cache ulang.** Setelah dilatih, LoRA dibekukan. Feature tiap modalitas dihitung sekali dengan LoRA miliknya untuk seluruh pasien, disimpan di `cache/feat/dinov2_lora/{run}/`. Feature silang (citra modalitas j lewat LoRA_i) untuk pasien eval run itu disimpan untuk matriks spesialisasi.
3. **Tahap 3 dan TPE** dijalankan penuh untuk `dinov2_lora` seperti backbone lain (hyperparameter sendiri).
4. **Pemilihan:** §11.5 butir 6. Yang tidak terpilih tetap dilaporkan hasil CV-nya.
5. **Biaya:** LoRA tiap expert digabung ke salinan bobot dasarnya (`W + skala · B A`) sehingga tiap expert memakai backbone hasil gabungan tanpa overhead LoRA.

**Konsekuensi untuk naskah skripsi:** Bab 2 perlu subbab singkat tentang LoRA; Bab 3 perlu menjelaskan LoRA per modalitas dan pemilihan backbone lewat CV.

---

## 19. Struktur kode

```text
skripsi-fazil/
  configs/
    base.yaml                 # seluruh konstanta §1, path, grid §12.1
  src/
    config.py, paths.py, common.py   # pemuat config, seluruh path, seed + 15 pola
    data/
      audit.py                # §2.4  → data/manifest.csv, outputs/audit/audit_report.md
      preprocess.py           # §3    → cache/img/{pid}.npz
      extract_features.py     # §4    → cache/feat/{backbone}/{pid}.npy
      splits.py               # §5    → splits/folds.json (holdout + CV), get_run
      images.py               # pembaca cache citra (training router dan biaya)
      datasets.py             # pembaca feature cache (training dan evaluasi saja)
    models/
      backbone.py             # DINOv2, ResNet-34, pemuatan bobot
      lora.py                 # §18.2, LoRAQV, set per modalitas, merge
      expert.py               # §6.1
      router.py               # §6.3, GateCNN
      fusion.py               # §6.2 masking, §6.4 fusion head
      methods.py              # Proposed, ConcatFusion, PostExpertGating, StaticWeightGating, SingleModality
      checkpoints.py          # simpan / muat checkpoint Tahap 2 dan Tahap 3 per run
    inference/
      decision_rules.py       # §12, top_p, top_k, threshold
      end_to_end.py           # §7.2, dari citra ke prediksi, dipakai §14
    losses/
      wce.py                  # §9.1
      entropy.py              # §9.2
      curriculum.py           # §9.3
    train/
      stage2_experts.py       # §10.2 (frozen) + matriks spesialisasi out-of-fold
      stage2_lora.py          # §18.2, Tahap 2 LoRA per modalitas + cache feature
      usefulness_targets.py   # §9.4 v3, logit expert cross-fit untuk target loss kegunaan
      stage3_routing.py       # §10.3
    tune/
      tpe_search.py           # §11
    eval/
      metrics.py              # §13.1
      patterns.py             # §13.3
      operating_point.py      # §12.3, dari prediksi CV out-of-fold
      select_backbone.py      # §11.5 butir 6, frozen vs LoRA lewat CV
      predict.py              # §7.2, §13.3, prediksi --set cv (out-of-fold) / --set test → parquet
      bootstrap.py            # §15
      diagnostics.py          # §16
      subgroup.py             # §17
      qualitative.py          # §17
      figures.py              # matriks spesialisasi, kurva aturan keputusan
    cost/
      common.py               # konfigurasi yang diukur, backbone per modalitas, citra test di RAM
      latency.py              # §14
      flops.py                # §14
  tests/                      # §20
  outputs/
    audit/  preprocess/  tuning/{backbone}/  checkpoints/{backbone}/{stage2,stage3}/  selection/
    operating_points/{backbone}.json  predictions/{backbone}/{cv,test}/  results/{backbone}/{cv,test}/  figures/{backbone}/
```

**Antarmuka metode.** Seluruh metode di `methods.py` memiliki dua fungsi yang sama:

```python
def forward_train(self, h, center, c) -> tuple[Tensor, Tensor | None]:
    """h: (B, 4, d) feature rata-rata dari cache. Kembalian: logits (B, 2), w (B, 4) atau None."""

def predict(self, h, center, c, rule=None, value=None) -> dict:
    """Kembalian: prob (B, 2), w, S (B, 4) bool. rule hanya berlaku untuk metode yang diusulkan."""
```

`end_to_end.py` memakai router, aturan keputusan, backbone, expert, dan fusion head yang sama, tetapi mulai dari citra.

**Format prediksi** `outputs/predictions/{backbone}/{cv|test}/{method}.parquet`, satu baris per pasien per pola:

```text
pid, run, pattern, y, prob1, w_T1, w_T1c, w_T2, w_FLAIR, S_T1, S_T1c, S_T2, S_FLAIR, rule, value
```

Satu format ini dipakai bersama oleh metrik, bootstrap, diagnostik, subgroup, dan analisis kualitatif.

---

## 20. Tes otomatis

Seluruh kesalahan di bawah tidak memunculkan error message dan hasilnya tetap terlihat masuk akal, jadi masing-masing perlu tes sendiri.

| Tes | Yang diperiksa |
|---|---|
| `test_splits` | Holdout lepas dan lengkap; tiap pasien train tepat sekali out-of-fold |
| `test_test_set_isolated` | Test tidak pernah masuk train atau early stopping run mana pun; hanya run final yang mengevaluasinya |
| `test_backbone_frozen` | Backbone frozen: parameter `requires_grad` = 0; LoRA: bobot dasar frozen, awal training identik dengan frozen, merge = forward LoRA |
| `test_mask_identical` | Brain mask keempat modalitas identik (§2.4 butir 7) |
| `test_slice_independent` | Indeks slice tidak berubah jika salah satu modalitas diganti nol |
| `test_masking` | Bobot modalitas dengan `c_i = 0` tepat 0 dan tidak pernah masuk `S` |
| `test_entropy_form` | `H̄` dan `H(w̄)` berbeda pada contoh sintetis; loss memakai `H̄` dengan tanda positif |
| `test_rule_equivalence` | §12.2 pada ke-15 pola |
| `test_top_p_tolerance` | `p = 1,0` tidak pernah memilih modalitas yang tidak tersedia |
| `test_threshold_nonempty` | Threshold tidak pernah menghasilkan himpunan kosong |
| `test_rules_not_in_training` | Tidak ada modul di `src/train/` dan `src/tune/` yang mengimpor `decision_rules` |
| `test_no_cache_in_cost` | Tidak ada modul di `src/cost/` dan `end_to_end.py` yang mengimpor pembaca feature cache |
| `test_skip_is_real` | Pada `end_to_end`, backbone dipanggil tepat `|S|` kali per pasien (dihitung dengan forward hook) |
| `test_operating_point_before_test` | Nilai operasional dan backbone terpilih ditulis sebelum prediksi test pertama dibuat |
| `test_router_v2` | Target kegunaan termasking dan ternormalisasi; input router cache = end-to-end; study TPE lama ditolak |
| `test_usefulness_crossfit` | Logit cross-fit tiap pasien berasal dari expert yang tidak dilatih padanya; Tahap 3 menolak berjalan tanpa logit cross-fit; sidik study TPE memuat target kegunaan |

---

## 21. Urutan pengerjaan

Mengikuti Tabel 3.6: training model Oktober–November, evaluasi November `[P 3.4]`.

| # | Langkah | Selesai jika |
|---|---|---|
| 1 | Lingkungan | DINOv2 termuat dari torch hub; bf16 berjalan di RTX 5090 |
| 2 | Audit | §2.4 lulus semua; `manifest.csv` tersedia |
| 3 | Preprocessing | `cache/img/` lengkap; visual check ≥ 10 pasien; laporan cakupan tumor oleh anchor (§3.1) |
| 4 | Splitting | `folds.json` (holdout + CV); `test_splits`, `test_test_set_isolated` lulus |
| 5 | Ekstraksi feature | `cache/feat/dinov2_vitb14/` (dan `resnet34/`) lengkap |
| 6 | Tahap 2 | frozen: 6 run × 4 modalitas; LoRA: 6 run × 4 modalitas + cache; **matriks spesialisasi out-of-fold** |
| 7 | TPE | 3 konfigurasi per backbone, objective CV |
| 8 | Tahap 3 | Seluruh metode × 6 run per backbone; konfigurasi terpilih |
| 9 | Prediksi CV, pemilihan backbone, nilai operasional | `selection/backbone.json`, `operating_points/{backbone}.json` |
| 10 | Prediksi test | Backbone terpilih (dan ResNet-34), seluruh metode, 15 pola |
| 11 | Evaluasi dan statistik | §13, §15 (test utama, CV pendukung) |
| 12 | Biaya komputasi | §14 lengkap |
| 13 | Diagnostik, subgroup, kualitatif | §16, §17 |
| 14 | Sensitivity ResNet-34 | §18.1 |

Langkah 6 adalah gerbang: kalau spesialisasi tidak terbentuk, premis MoE tidak terpenuhi dan rancangan diperiksa ulang sebelum lanjut.

---

## 22. Keputusan `[K]` dan ketidaksesuaian yang ditemukan di proposal

Bagian ini mengumpulkan semua yang **tidak** tertulis jelas di proposal. Butir 1–4 adalah ketidaksesuaian di dalam proposal yang sebaiknya dibicarakan, butir 5 dan seterusnya keputusan implementasi biasa.

### Perlu diperhatikan

1. **Arah entropy regularizer.** Proposal (Pers. 2.35) meminimalkan `H̄` supaya router memilih expert sesedikit mungkin, tanpa load balancing (`α = 0`), tetapi Bab 3 menyebutnya konfigurasi *anti-collapse*. Meminimalkan `H̄` tanpa load balancing tidak mencegah collapse; arahnya justru dapat mendorong collapse, karena seluruh pasien boleh terpusat ke expert yang sama. Kode mengikuti proposal persis. `H(w̄)` dipantau sebagai diagnostik (§16), dan kalau collapse terjadi, itu dilaporkan sebagai temuan RQ1. Penamaan "anti-collapse" sebaiknya didiskusikan dengan pembimbing.
2. **"Learning rate expert" pada Tabel 3.5.** Pencarian hanya berjalan di Tahap 3, padahal adapter dan expert head frozen di tahap itu. Di kode dipetakan ke learning rate fusion head, dan Tahap 2 memakai nilai awal tabel (§11.2).
3. **Single-Modality Baseline dan hyperparameter.** Bab 3 menyebut metode ini memakai hyperparameter hasil pencarian, tetapi menurut Tabel 3.3 metode ini hanya menjalankan expert T1c, yang dilatih di Tahap 2 dan tidak memiliki komponen Tahap 3. Di kode, Single-Modality Baseline adalah expert T1c Tahap 2 apa adanya.
4. **Jumlah pasien.** Beberapa kalimat proposal menyebut prediksi out-of-fold "untuk seluruh 501 pasien", padahal enam studi follow-up dikeluarkan sehingga hitungan sebelumnya 495. Kode memakai `N` hasil hitungan manifest.

### Keputusan implementasi

5. Fusion pada Pers. (2.28) memakai feature expert `u_i = a_i(h_i)` (§6.4).
6. Agregasi 28 anchor: rata-rata feature (§4).
7. Crop bounding box dengan margin 5% lalu resize bilinear ke 224 × 224; tanpa normalisasi ImageNet; tanpa augmentation (§3).
8. Ukuran adapter 256, aktivasi GELU; GateCNN 4 blok, GroupNorm 8 grup (§6).
9. Curriculum learning: kesulitan dari rata-rata CE expert Tahap 2 pada train set, pacing linear `lam0 = 0,3`, `E_c = 20` (§9.3).
10. Batch 32 pasien; learning rate konstan tanpa scheduler (§10).
11. Validation loss rata-rata atas 15 pola untuk early stopping dan objective TPE (§10.3, §11.4).
12. TPE 40 trial per konfigurasi per backbone, objective rata-rata L_val 5 fold CV, MedianPruner per fold (5 trial awal); nilai awal tabel sebagai trial pertama (§11).
13. Konfigurasi anti-collapse dipilih per backbone dari rata-rata L_val 5 fold CV (§11.5).
14. Grid Top-p berlangkah 0,05; penjaga himpunan kosong pada threshold (§12).
15. Nilai operasional dipilih dari AUC dan jumlah expert rata-rata 15 pola pada prediksi CV out-of-fold (§12.3).
16. Ambang klasifikasi 0,5 untuk precision, recall, F1, balanced accuracy (§13.1).
17. Batas pengukuran biaya dimulai dari citra 2.5D di RAM; batch 16 untuk batched inference; model final, pasien test (§14).
18. Kondisi utama uji non-inferiority: keempat modalitas tersedia (§15).
19. Angka seed: splitting 42, Optuna 2026, bootstrap 7 (§1).
20. Berkas citra memakai versi koreksi bias-field `_bias` (§2.1). Keputusan penulis 13 Oktober 2026.
21. Output tuning, pemilihan konfigurasi, nilai operasional, hasil, dan gambar dipisah per backbone (`outputs/…/{backbone}`), supaya hasil DINOv2 dan ResNet-34 tidak saling menimpa (§11.4, §12.3, §19).
22. Pada konfigurasi curriculum, checkpoint terbaik dan penghitung early stopping baru berjalan mulai epoch `E_c`, yaitu saat model sudah melihat seluruh data train (§9.3).
23. `test_slice_independent` ditafsirkan sebagai: indeks slice dan bounding box adalah fungsi dari brain mask saja, sehingga mengubah intensitas satu modalitas tidak mengubahnya, dan channel modalitas yang dinolkan tidak memengaruhi output router (§20).
24. Pre-Execution Gating pada pengukuran biaya dijalankan sebagai Top-p dengan `p = 1,0`, sehingga biaya aturan keputusan ikut terhitung (§14).
25. Tiga pasien gagal kriteria butir 7 audit (Dice brain mask < 0,999): 0016, 0435, 0455. Kriteria tidak dilonggarkan; ketiganya dicatat sebagai anomali beserta penyebabnya, tetap masuk analisis, dan ditangani oleh common brain mask berupa irisan keempat modalitas (§2.4, §3). Keputusan penulis 13 Oktober 2026.
26. Jumlah anchor 24 (jarak tetap 3), bukan 16 seperti proposal: dengan 16 × 3, 14 pasien lesinya dan 30 pasien core-nya sama sekali tidak terlihat, lebih banyak di kelas minoritas; dengan 24 × 3 menjadi 4 dan 8 (§3.1). **Menyimpang dari proposal; Bab 3 proposal perlu direvisi.** Kode cek cakupan (`src/data/lesion_check.py`) dipertahankan. Keputusan penulis 13 Oktober 2026. Diganti menjadi 28 anchor pada 19 November 2026 (butir 46).
27. **Desain evaluasi baru** (§5): holdout train/val/test 64/16/20 sekali di awal, 5-fold CV di train untuk seluruh pemilihan; menggantikan nested 5-fold × 3 seed. **Menyimpang dari proposal [P 3.3.3]; proposal dan `context.md` §10 perlu direvisi.** Keputusan penulis 13 Oktober 2026.
28. **Satu seed training (0)** menggantikan tiga seed; ketidakpastian dilaporkan sebagai IK bootstrap pasien (§13.2). Keputusan penulis 13 Oktober 2026.
29. **DINOv2 + LoRA per modalitas sebagai kandidat backbone utama**, dipilih terhadap frozen lewat rata-rata L_val CV (§11.5 butir 6, §18.2). **Menyimpang dari Batasan Penelitian butir 4.** Keputusan penulis 13 Oktober 2026.
30. Gerbang spesialisasi dihitung dari prediksi out-of-fold seluruh pasien train, bukan per fold pada validation kecil (§10.2); hasil percobaan desain lama dicatat di §10.2.
31. **Putaran pertama (router v1) sudah mengevaluasi test holdout** (14 Oktober 2026): backbone terpilih `dinov2_lora` (L_val CV 0,4476 vs frozen 0,4489, praktis seri), nilai operasional Top-p 0,05 / Top-k 1 / threshold 0,5 (1 expert), router tidak adaptif (selalu T1c di test). AUC test kondisi lengkap: Top-p 0,921 [0,859–0,973], Single-Modality T1c 0,920, seluruh expert 0,911; di CV out-of-fold Top-p 0,874 lebih rendah dari Single-Modality 0,888. Hasil ini **diarsipkan** (`tools/archive_round.py`, `outputs/archive/2026-10-14_router_v1/`) dan **wajib dilaporkan**; perbaikan v2 diputuskan dari temuan CV, tetapi evaluasi test kedua tidak lagi sepenuhnya buta terhadap test, dan itu ditulis terbuka di naskah.
32. Router v2: input 6 anchor 112 × 112, pooling rata-rata + maksimum (§6.3). Keputusan penulis 14 Oktober 2026.
33. Loss kegunaan expert untuk router metode yang diusulkan (§9.4), `lambda_use` dan `tau_use` dicari TPE; batas bawah `lr_router` 1e-4 (§11.2). Keputusan penulis 14 Oktober 2026.
34. Margin pemilihan nilai operasional 0,01 (v1: 0,05), terpisah dari margin non-inferiority 0,05 (§12.3, §15); diagnostik adaptivitas router (SD bobot antarpasien, porsi pasien berganti modalitas, Top-1 adaptif vs expert tunggal terbaik) dilaporkan bersama nilai operasional. Keputusan penulis 14 Oktober 2026.
35. **Putaran kedua (router v2), CV saja, test tidak disentuh** (2 November 2026). Backbone terpilih berbalik ke `dinov2_vitb14` (L_val CV 0,4504 vs LoRA 0,4633; LoRA lebih baik di 2 dari 5 fold), konfigurasi `proposed_curriculum` (0,4504 vs entropy 0,4531). Pilihan konfigurasi dan nilai operasional sama bila dihitung dari validation set seperti tertulis di proposal. Seluruh expert, AUC OOF lengkap / rata-rata 15 pola: diusulkan 0,905 / 0,872, Post-Expert Gating 0,899 / 0,866, Static-Weight 0,885 / 0,866, Concat 0,885 / 0,862. Ketiga aturan kembali ke 1 expert karena Top-1 hanya kehilangan 0,0012 AUC 15 pola (0,8709 vs 0,8721) dengan E\|S\| 1,00 vs 2,13. Router bervariasi (SD 0,073), dan Top-1 lengkap 0,916 vs T1c tetap lewat model yang sama 0,899 (selisih +0,017, IK 95% +0,003 sampai +0,033). Namun keunggulan itu hampir seluruhnya dari fold cv2 (0,917 vs 0,817; tanpa cv2 0,9176 vs 0,9150), tempat expert T1c Tahap 2 berhenti di epoch 7 (fold lain 17–38) dan router beralih ke FLAIR. Preferensi per pasien tidak menggeneralisasi (Spearman ±0,9 di train, 0,05–0,21 out-of-fold). Arsip: `outputs/archive/2026-11-02_router_v2/`, termasuk keluaran notebook 06–08. Dilaporkan sebagai bagian dari proses.
36. **Target kegunaan cross-fit** (§9.4 v3) untuk putaran ketiga, satu percobaan saja: bila router masih tidak menggeneralisasi, hasilnya dilaporkan apa adanya (hemat biaya, manfaat pemilihan per pasien kecil) tanpa perubahan rancangan lagi. Diagnostik adaptivitas kini membandingkan Top-1 dengan modalitas tetap lewat model yang sama (IK 95% bootstrap berpasangan), melaporkan Spearman out-of-fold, dan merinci per fold (§12.3). Keputusan penulis 3 November 2026.
37. **Hasil putaran ketiga** (CV, test belum disentuh, 3 November 2026): backbone tetap dinov2_vitb14 (L_val 0,4513 vs LoRA 0,4630), konfigurasi berganti ke proposed_entropy (0,4513 vs curriculum 0,4561; λ_use terpilih 0,14, kecil). AUC dense OOF lengkap / 15 pola: usulan 0,910 / 0,873, post-expert 0,899 / 0,866, static 0,884 / 0,864, concat 0,881 / 0,858. Ketiga aturan kembali memilih 1 expert (AUC 15 pola 0,869 vs acuan 0,873). Kriteria keberhasilan cross-fit **tidak** terpenuhi: Spearman out-of-fold 0,08 (putaran 2: 0,10), pasien beralih 1,9 %, SD bobot 0,031; Top-1 0,911 vs T1c tetap lewat model yang sama 0,896 (+0,014, IK 95 % −0,000 s.d. +0,030), dan keunggulan hanya dari cv0 (+0,013) dan cv2 (+0,069, dominan FLAIR walau target cross-fit cv2 memilih T1c; expert T1c Tahap 2 cv2 berhenti di epoch 7, jadi dominasi ini datang dari loss klasifikasi). Konfigurasi curriculum (λ_use 3,1) lebih bervariasi (beralih 11,7 %) tetapi Spearman out-of-fold 0,04. Sesuai butir 36 hasil dilaporkan apa adanya: manfaat pemilihan selektif adalah biaya (1 dari 4 expert dengan penurunan AUC kecil), router praktis berperan sebagai urutan prioritas modalitas yang dipelajari (T1c lebih dulu, cadangan saat modalitas hilang); pemilihan per pasien tidak terbukti menggeneralisasi.
38. **Hasil test putaran ketiga** (evaluasi test kedua; yang pertama butir 31, backbone dinov2_lora). dinov2_vitb14, 99 pasien (20 kelas 0), kondisi lengkap: Top-p/Top-k/threshold 0,848 [0,754–0,926] dengan 1 expert; usulan dense 0,878; post-expert 0,869; concat 0,895; static 0,893; Single-Modality T1c 0,859. Rata-rata 15 pola: Top-p 0,849 vs post-expert 0,866, concat 0,876, static 0,875. Uji utama non-inferiority (margin 0,05, kondisi lengkap) **tidak terpenuhi** terhadap ketiga pembanding (batas bawah IK −0,107 / −0,061 / −0,101); pada rata-rata 15 pola hanya terhadap post-expert (−0,016 [−0,032; −0,002]). Pada CV (pendukung) semua non-inferior. Penyebab pasca-hoc: router run final memberi bobot terbesar ke FLAIR untuk **seluruh** 99 pasien (SD bobot ≈0,02), padahal FLAIR modalitas tunggal terlemah di test (singleton lewat model sama: T1 0,854, T1c 0,865, T2 0,843, FLAIR 0,848). Polanya sama dengan cv2: expert T1c Tahap 2 run final berhenti di epoch 8 dan target cross-fit T1c run final terburuk (NLL 0,557). Diagnostik adaptivitas di notebook 08 hanya merinci run CV sehingga modalitas dominan run final tidak terlihat sebelum test; ini dicatat sebagai keterbatasan. Selisih antarmetode di test berada dalam IK yang lebar (±0,08). Tidak ada perubahan rancangan setelah melihat test; hasil dilaporkan apa adanya.
39. **Notebook 10–12 putaran ketiga** (test, 5 November 2026). Diagnostik: entropy bobot usulan per pasien 0,936 ≈ entropy bobot rata-rata 0,938 (semua pasien mendapat distribusi yang sama); curriculum 0,994 (hampir seragam); post-expert gating justru bervariasi (SD bobot T2/FLAIR ≈0,19). Subgroup IDH: AUC di dalam tiap subgroup jauh lebih rendah (Top-p mutant 0,62 dengan 13/6 pasien, wildtype 0,79 dengan 7/73), sehingga sebagian besar kemampuan diskriminasi semua metode mengikuti status IDH; IK sangat lebar. Tiga pasien test dengan inti tumor tidak terlihat anchor, satu (0521) masuk 5 prediksi terburuk. Biaya (RTX 5090, kondisi lengkap): Top-1 17,6 ms dan 1.112 GFLOPs per pasien vs 62–64 ms dan 4.447 GFLOPs untuk metode 4 expert (3,6× lebih cepat, 4,0× lebih sedikit FLOPs); router 1,4 ms dan 0,12 GFLOPs. Pembanding adil Single-Modality (rata-rata 8 pola yang memuat T1c): CV Top-1 0,905 vs T1c 0,903; test 0,851 vs 0,860. Notebook 12 hanya berisi dinov2_vitb14 di test (LoRA belum dievaluasi di test pada putaran ini, ResNet-34 tidak dilatih).
40. **Audit penyebab hasil di bawah ekspektasi** (5 November 2026, analisis pasca-hoc, test tidak dipakai untuk keputusan). (a) **Cacat evaluasi CV**: pada run cv0..cv4 fold k dipakai sekaligus untuk early stopping dan sebagai prediksi out-of-fold (`get_run`: val = eval). Diulang dengan early stopping di paruh lain fold, AUC OOF expert Tahap 2 turun T1 0,835→0,785, T1c 0,903→0,861, T2 0,794→0,753, FLAIR 0,843→0,811; T1c tanpa bias ≈ test (0,859). Seluruh angka CV dan keputusan berbasis CV (backbone selisih L_val 0,012, konfigurasi 0,005, margin titik operasi 0,01) berada di dalam bias/noise ini. (b) **Early stopping pada set kecil tidak stabil**: epoch terbaik 0–43 untuk modalitas yang sama; expert T1c run final berhenti di epoch 8, sehingga router run final menghindari T1c. (c) **Ruang routing kecil dan tidak dapat dipelajari**: korelasi logit antar-expert 0,65–0,81; rata-rata sederhana 4 expert tanpa pelatihan AUC test 0,889 (≈ concat 0,895), sedangkan Top-1 membuang manfaat ensemble ini; preferensi per pasien tidak menggeneralisasi (Spearman OOF 0,08). (d) **Uji utama kurang daya**: dengan 20 pasien kelas 0 di test, setengah lebar IK selisih AUC berpasangan ≈0,04–0,06, sehingga margin 0,05 sering gagal walau dua metode setara (daya ≈40 % terhadap concat bila selisih sebenarnya 0). (e) **Konfounding IDH**: AUC di dalam subgroup IDH jauh lebih rendah. (f) Representasi: probe linear pada feature train (CV bersarang) memberi T1c 0,892 untuk rata-rata 24 anchor; pemilihan anchor bertumor tidak membantu per modalitas (T1c 0,877–0,897), max-pooling lebih buruk (0,824). Expert MLP Tahap 2 tanpa bias (≈0,86) sedikit di bawah probe linear teregularisasi.
41. **Perbaikan teknis: nested CV, tanpa early stopping, frozen saja** (keputusan penulis 5 November 2026). (1) Split: outer 5-fold stratified atas 495 pasien (tiap pasien tepat sekali menjadi pasien uji; ±99 per fold, ±20 kelas 0), inner 5-fold di dev (±396) tiap outer fold; `splits/folds.json` berformat `design: nested_cv`. Seluruh pemilihan (epoch, TPE, gerbang, konfigurasi, nilai operasional) dibuat per outer fold dari inner CV; refit di seluruh dev; hasil utama = gabungan prediksi pasien uji kelima outer fold (495 pasien, 99 kelas 0). (2) Early stopping dihapus: tiap run inner dilatih sampai max_epochs (Tahap 2: 100, Tahap 3: 60) sambil merekam loss fold eval; kurva kelima fold digabung (rata-rata berbobot jumlah pasien), dihaluskan rata-rata bergerak 5 epoch, argmin = jumlah epoch tetap untuk run inner dan refit (`src/train/epochs.py`). Tahap 2: per modalitas. Tahap 3: epoch menjadi bagian objective TPE (objective = minimum kurva halus; curriculum ≥ E_c); concat/static memakai kurvanya sendiri. Fold eval tidak lagi memilih epoch run itu sendiri. (3) Backbone LoRA dan pemilihan backbone dikeluarkan (`archive/retired_code/`); backbone utama `dinov2_vitb14`, `resnet34` tetap sebagai sensitivity. (4) Biaya diukur pada model refit outer fold 0. Diverifikasi: 37 tes lulus, 2 dilewati karena berkas lama, uji asap seluruh pipeline dan seluruh sel notebook 03, 05–12 dengan pengaturan mini pada data sungguhan (keluaran di luar `outputs/`).
42. **Hasil putaran nested CV** (dijalankan 5–6 November 2026, notebook 03, 05–12). (1) Tahap 2: epoch tetap per outer fold bervariasi (T1c 8–28), gerbang spesialisasi lulus di kelima outer fold (diagonal 0,817–0,861, luar 0,683–0,729). (2) TPE: L_cv entropy vs curriculum hampir sama di tiap outer fold (selisih ≤0,001); terpilih curriculum di outer 0, 1, 3 dan entropy di outer 2, 4. Satu-satunya epoch di batas atas: post_expert_gating outer 4 (60). (3) Nilai operasional dari inner OOF: 1 expert di outer 0–2, 2 expert di outer 3–4; router tidak adaptif (SD bobot 0,002–0,013 di pasien uji, Spearman out-of-fold ≈0), modalitas dominan T1c di outer 0–3 dan T2 di outer 4. (4) 495 pasien uji, kondisi lengkap: Top-p 0,875 [0,840–0,908] dengan rata-rata 1,6 expert; concat 0,886, static 0,890, post-expert 0,891, pre-execution dense 0,888, T1c tunggal 0,869. Non-inferiority (margin 0,05) terpenuhi terhadap ketiga pembanding (selisih −0,011/−0,015/−0,016, batas bawah IK ≥ −0,033), tetapi Top-p secara statistik lebih rendah dari post-expert gating (IK atas −0,002). (5) IDH: AUC mutant 0,65–0,74, wildtype 0,87–0,90 (konfounding tetap). (6) Biaya (outer 0, 1 expert): 17,4 vs 61–63 ms, 1112 vs 4447 GFLOPs. (7) Sensitivitas resnet34 belum dijalankan (nb12 hanya berisi dinov2_vitb14).
43. **Final model dan pemeriksaan train/val/test** (arahan pembimbing, keputusan penulis 16 November 2026). (1) **Final model** (`src/train/final_model.py`, notebook 13): prosedur pemilihan yang sama dengan setiap outer fold dijalankan pada seluruh 495 pasien dengan kunci outer `full` (5-fold CV seluruh data untuk epoch Tahap 2, gerbang spesialisasi, target cross-fit, TPE 3 × 40 trial, pemilihan konfigurasi, epoch concat/static, dan nilai operasional dari prediksi out-of-fold set `final_inner`; inner split seed 42 + 5), lalu refit di seluruh pasien. Hyperparameter kelima outer fold tidak dipakai langsung. Final model tidak punya pasien uji; perkiraan performanya = nested CV (Varma & Simon, 2006; Cawley & Talbot, 2010; Krstajic dkk., 2014). Kestabilan pemilihan dilaporkan sebagai tabel outer fold vs final model (`outputs/results/{backbone}/final_model/stability.csv`). Biaya (notebook 11) kini diukur pada final model (`cost.outer: full`) dengan citra 99 pasien uji outer fold 0 (`cost.image_outer`), hanya untuk biaya. (2) **Pemeriksaan train/val/test** (`src/eval/holdout_check.py`, notebook 14), pendukung: satu split stratified seed 42, train 316 / val 80 / test 99 (kelas 0: 63 / 16 / 20), kunci `holdout` di `splits/folds.json`. Kandidat = konfigurasi kelima outer fold (epoch Tahap 2, konfigurasi dan hyperparameter Tahap 3, epoch, nilai operasional). Setiap kandidat dilatih di train; setiap metode memilih kandidatnya di val dengan L_val terendah (`holdout_check.selection`), lalu kandidat terpilih diuji satu kali di test (15 pola, non-inferiority). Pemilihan sengaja di val, bukan di test, karena memilih yang terbaik dari lima di test membuat angkanya terlalu optimis. Keterbatasan yang harus ditulis: test hanya 99 pasien; hyperparameter kandidat dipilih di nested CV yang datanya mencakup pasien test ini; prediksi seluruh pasien sudah dilihat di nested CV. (3) `splits/folds.json` dibuat ulang dengan kunci `full` dan `holdout`; outer fold dijaga identik (pembuatan ulang dihentikan bila berbeda, `test_outer_folds_unchanged_by_new_keys`).
44. **Hasil final model dan pemeriksaan train/val/test** (notebook 13, 14, 11 dijalankan 16 November 2026, tanpa galat). (1) Final model: gerbang spesialisasi lulus (diagonal rata-rata 0,832); epoch Tahap 2 T1 20, T1c 21, T2 6, FLAIR 9; konfigurasi terpilih proposed_entropy (L_cv 0,4607 vs curriculum 0,4625, selisih 0,002), epoch Tahap 3 29, lambda_use 0,10, beta 0,0037; nilai operasional Top-p 0,05, Top-k 1, threshold 0,5 (selalu 1 expert). Router tetap tidak adaptif (SD bobot 0,008, 9,9% pasien beralih modalitas, Spearman out-of-fold 0,05); Top-1 AUC out-of-fold 0,894 vs T1c tetap 0,900 (selisih −0,006 [−0,020; 0,007]). Pilihan konfigurasi dan epoch berbeda antar outer fold (`stability.csv`), sesuai dengan L_cv entropy dan curriculum yang hampir sama. (2) Pemeriksaan train/val/test: kandidat terpilih di val (L_val) adalah outer 2 untuk proposed, concat, static dan outer 3 untuk post-expert dan T1c. Test 99 pasien, kondisi lengkap: Top-p 0,885 [0,808–0,949] dengan 1 expert, concat 0,888, static 0,889, post-expert 0,884, dense 0,893, T1c 0,868. Seluruh AUC nested CV berada di dalam IK 95% holdout. Non-inferiority (margin 0,05) terpenuhi terhadap post-expert dan static, tetapi tidak terhadap concat (batas bawah IK −0,0507) walaupun selisihnya hanya −0,003; penyebabnya IK lebar pada 20 pasien kelas 0, bukan AUC yang lebih rendah. Rata-rata 15 pola: Top-p 0,860, non-inferior terhadap ketiganya. (3) Biaya final model: Top-p 17,7 ms vs 62–64 ms (batch 1), 1112 vs 4447 GFLOPs per pasien (3,6× lebih cepat, 4,0× lebih sedikit FLOPs); router 0,12 GFLOPs dan ±1,5 ms.
45. **EDA sebelum keputusan teknis** (arahan pembimbing, 19 November 2026; `src/data/eda.py`, notebook 01b, output `outputs/eda/`). Keputusan kelompok B dan C tidak memakai label kelas; segmentasi tumor hanya untuk memeriksa cakupan dan ukuran. Temuan: (A1) kelas 0 = 99 (20%), 19–20 per fold uji, bobot WCE 2,5 / 0,625; (A2) 495 pasien, tidak ada modalitas hilang, jadi modalitas hilang disimulasikan; (A3) IDH mutant 76% kelas 0 vs 7% kelas 1; (B4) 240 × 240 × 155, 1 mm, affine identik di keempat modalitas dan segmentasi; (B5) 3 anomali mask; (B6) median intensitas antarpasien berselisih 10–26×, maks/p99 median 1,3–1,8, CV median per slice `_bias` < mentah pada 93–99% pasien; (B7) sisi bbox 162–229, faktor skala median 1,16, core median 3 patch (21 pasien < 1 patch), bbox tidak memotong lesi (min 0,9999); (C8) pusat massa lesi median +7 slice dari z_c (63% di atas), tebal lesi median 63, core 42; (C9) median voxel core terlihat 0,817 / 0,959 / 0,999 / 1,000 untuk 16 / 20 / 24 / 28 anchor × jarak 3, core tidak terlihat 30 / 16 / 8 / 4 pasien; jarak 2 dan 4 lebih buruk (24 × 2: 0,829; 24 × 4: 0,749); menggeser jendela 24 × 3 sejauh +3 s.d. +9 slice hanya menurunkan core tidak terlihat 8 → 4–6 dan menaikkan slice core terbesar terlihat 89% → 91–93%, jadi jendela tetap simetris; (C10) core tampak di ≥ 1 dari 6 slice router pada 96% pasien vs 64% bila hanya slice pusat. Tidak ada keputusan yang berubah saat itu; jumlah anchor kemudian diganti menjadi 28 (butir 46).
46. **Jumlah anchor diganti 24 → 28 × jarak 3** (keputusan penulis 19 November 2026, setelah EDA butir 45). Dasar keputusan hanya cakupan tumor dari segmentasi penyedia, tanpa label kelas dan tanpa hasil model atau test: persentil 10 porsi voxel core terlihat 0,47 (24) → 0,74 (28), core tidak terlihat 8 → 4 pasien, lesi 4 → 3, slice core terbesar terlihat 89% → 94%. Setelah 28, pasien tanpa core terlihat hampir tidak turun lagi (3 pada 32 anchor, 2 pada 36), sedangkan biaya backbone naik 14–17% per 4 anchor; persentil 10 masih naik pada 32 (0,91), jadi 28 adalah kompromi cakupan dan biaya (1,75× proposal), bukan optimum yang tajam. Jendela tetap simetris (pergeseran +3 s.d. +9 slice hanya menurunkan core tidak terlihat 4 → 3). Konsekuensi: router membaca anchor indeks 0, 5, 11, 16, 22, 27; seluruh pipeline dijalankan ulang (cache citra, feature, nested CV, final model, pemeriksaan train/val/test, biaya). **Hasil putaran 24 anchor diarsipkan di `outputs/archive/2026-11-19_anchor24/` (termasuk cache) dan tetap dilaporkan sebagai pembanding.** Perubahan ini dibuat setelah hasil nested CV dan test putaran 24 anchor terlihat, dan test set train/val/test dievaluasi sekali lagi; keduanya ditulis terbuka di Bab 3/4.
47. **Hasil putaran 28 anchor** (notebook 02, 03, 01b, 04–14 dijalankan 19 November 2026, tanpa galat; log `outputs/run_anchor28.log`; pembanding 24 anchor di `outputs/archive/2026-11-19_anchor24/`). (1) Expert Tahap 2, AUC nested CV 495 pasien (24 → 28): T1 0,807 → 0,824, T1c 0,869 → 0,879, T2 0,800 → 0,797, FLAIR 0,825 → 0,847. (2) Nested CV, kondisi lengkap, AUC (24 → 28): Top-p 0,875 → 0,892 (1,6 expert), concat 0,886 → 0,891, static 0,890 → 0,900, post-expert 0,891 → 0,904, dense (pre-execution p = 1) 0,888 → 0,898, T1c 0,869 → 0,879. Rata-rata 15 pola: Top-p 0,854 → 0,867. Non-inferiority Top-p (margin 0,05) terpenuhi terhadap ketiga pembanding; selisih terhadap post-expert −0,012 [−0,026; +0,002], tidak lagi signifikan di bawah post-expert (24 anchor: −0,016, IK seluruhnya negatif). (3) Final model: tetap proposed_entropy (L_cv 0,4527 vs curriculum 0,4579), Tahap 2 epoch T1 20, T1c 22, T2 6, FLAIR 20, Tahap 3 epoch 22, nilai operasional Top-p 0,05 / Top-k 1 / threshold 0,5 (selalu 1 expert); router tidak adaptif (SD bobot 0,001, perpindahan 0%, Spearman held-out 0,03), Top-1 AUC 0,891 vs T1c tetap 0,902 (selisih −0,011 [−0,026; +0,005]). (4) Pemeriksaan train/val/test (316/80/99): kelima metode memilih kandidat outer 2 (proposed_curriculum); AUC test Top-p 0,877 [0,798–0,942] (1 expert), concat 0,901, static 0,899, post-expert 0,882, dense 0,902, T1c 0,873. Non-inferiority Top-p terpenuhi terhadap post-expert (−0,004 [−0,024; +0,012]) tetapi tidak terhadap concat (−0,024 [−0,072; +0,018]) dan static (−0,022 [−0,063; +0,014]); rata-rata 15 pola non-inferior terhadap ketiganya. Dengan 20 pasien kelas 0, IK ini lebar (lihat butir 40d). (5) Biaya (final model, 99 pasien, batch 1): Top-1 21,7 ms vs 78,3–80,1 ms (3,6×), 1297 vs 5188 GFLOPs (4,0×); semua metode naik sekitar 17–25% dibanding 24 anchor, rasio tetap.
48. **Sensitivity analysis backbone ResNet-34 frozen** (§18.1; notebook `notebooks/sensitivity_resnet34/` 04–11 dan 13 serta notebook 12 dijalankan 23 November 2026 tanpa galat, log `outputs/run_resnet34.log`; outer fold, split, dan 28 anchor sama dengan DINOv2; pemeriksaan train/val/test notebook 14 tidak dijalankan untuk ResNet-34). (1) Spesialisasi: gerbang lulus di kelima outer fold dan pada final model (rata-rata diagonal 0,800 vs luar diagonal 0,654; DINOv2 0,834 vs 0,708). AUC expert nested CV: T1 0,805, T1c 0,869, T2 0,782, FLAIR 0,836, semuanya sekitar 0,01–0,02 di bawah DINOv2 dengan urutan yang sama. (2) Nested CV 495 pasien, kondisi lengkap, AUC (DINOv2 → ResNet-34): Top-p 0,892 → 0,879 (1,6 → 2,6 expert), Top-k 0,893 → 0,877 (1,4 → 2,0), threshold 0,887 → 0,851 (1,0 → 1,0), concat 0,891 → 0,882, static 0,900 → 0,875, post-expert 0,904 → 0,881, T1c 0,879 → 0,869. Rata-rata 15 pola Top-p 0,855. Non-inferiority Top-p (margin 0,05) terpenuhi terhadap ketiga pembanding, pada kondisi lengkap (concat −0,003 [−0,018; +0,011], post-expert −0,002 [−0,014; +0,010], static +0,004 [−0,008; +0,017]) maupun rata-rata 15 pola. Aturan threshold (eksploratif) tidak non-inferior pada kondisi lengkap (selisih −0,024 s.d. −0,031). (3) Router: bobot hampir seragam (entropi ternormalisasi 0,98–0,99 vs DINOv2 0,90–0,96), T1c tetap paling besar tetapi selisihnya kecil (rata-rata bobot 0,30 vs DINOv2 0,35–0,45), Spearman bobot dan margin expert held-out |ρ| ≤ 0,17. Final model: proposed_curriculum (L_cv 0,5085 vs entropy 0,5092, praktis seri), nilai operasional Top-p 0,55 (3 expert) / Top-k 2 / threshold 0,44 (1 expert); SD bobot 0,0006, perpindahan 0,2%, Spearman held-out 0,03, Top-1 0,823 vs T1c tetap 0,834. (4) Biaya final model (99 pasien, batch 1): Top-p 19,8 ms, Top-k 13,8 ms, threshold 8,2 ms vs 23,8–25,6 ms untuk metode 4 expert; GFLOPs 616 / 410 / 205 vs 821. Backbone ResNet-34 sekitar 6× lebih murah per modalitas daripada DINOv2 (205 vs 1297 GFLOPs). **Kesimpulan:** arah kesimpulan utama tetap sama (spesialisasi lulus, Top-p non-inferior terhadap ketiga pembanding, router tidak adaptif per pasien dan memprioritaskan T1c), tetapi penghematan biaya bergantung pada backbone: karena bobot router ResNet-34 hampir seragam, Top-p memerlukan lebih banyak expert (rata-rata 2,6 pada nested CV, 3 pada final model), sehingga penghematan Top-p hanya sekitar 1,2–1,3× (DINOv2 3,6×). Penghematan sebesar DINOv2 hanya dicapai aturan threshold, yang pada ResNet-34 kehilangan AUC lebih besar.
49. **Pelengkap Bab 4: biaya per pola, non-inferiority per pola, dan gambar** (25 November 2026; analisis dari prediksi dan checkpoint yang sudah ada, tanpa training baru dan tanpa mengubah pilihan apa pun). (1) Biaya per pola: notebook 11 kini mengukur latency batch 1 dan FLOPs final model di ke-15 pola (`PATTERN_MODE = "all"`; batch 16 hanya kondisi lengkap, opsi `--batched` di `src/cost/latency.py`) dan menambah perkiraan FLOPs per pola dari jumlah expert nested CV (router + n × FLOPs backbone satu modalitas). Pembanding menjalankan semua modalitas tersedia, jadi penghematan relatif mengecil saat modalitas hilang dan hilang pada pola satu modalitas. Dari jumlah expert nested CV DINOv2, rasio FLOPs Top-p terhadap pembanding 2,5× (lengkap), 2,1–2,5× (3 modalitas), 1,7–2,0× (2 modalitas), 1,0× (1 modalitas). Latency terukur (batch 1, median, final model, 99 pasien outer 0): DINOv2 Top-p sekitar 21,5 ms di semua pola karena final model selalu menjalankan 1 expert, sedangkan pembanding turun dari 78–79 ms (lengkap) ke 59 ms (3 modalitas), 39–40 ms (2), dan 20 ms (1); rasio 3,6× / 2,7× / 1,8× / 0,92×, rata-rata 15 pola 1,95×. Pada pola satu modalitas metode yang diusulkan sekitar 8% lebih lambat karena overhead router. ResNet-34 (Top-p 0,55 menjalankan 3 expert pada pola lengkap dan 2 pada pola 3 dan 2 modalitas): 19,9 vs 24,0 ms (1,2×), 14,0 vs 18,0 ms (1,3×), 14,0 vs 12,1 ms (0,87×), 8,1 vs 6,3 ms (0,78×), rata-rata 15 pola 1,02×; penghematan latency ResNet-34 hanya ada saat tiga atau empat modalitas tersedia. (2) Non-inferiority per pola (`bootstrap_by_pattern.csv`, pendukung): selisih AUC berpasangan Top-p − pembanding di setiap pola serta rata-rata 7 pola tanpa T1c dan 8 pola dengan T1c, resample pasien sama dengan uji utama (hasil uji utama tidak berubah). DINOv2: tidak ada pola yang batas bawah IK-nya ≤ −0,05 (terendah −0,041, T1+T2 vs static); tanpa T1c selisih −0,006 / +0,003 / −0,007 terhadap concat / post-expert / static; IK seluruhnya di bawah 0 pada 8 dari 45 perbandingan (lebih rendah secara signifikan tetapi masih dalam margin), yaitu 4 terhadap post-expert (T1c+FLAIR, T1+T1c, T1+T1c+FLAIR, T1+T1c+T2) dan 4 terhadap static (T1c+FLAIR, T1+T2, T1+T1c, T1+T1c+FLAIR), semuanya pola dengan T1c kecuali T1+T2; pada tingkat kelompok, IK di bawah 0 untuk rata-rata tanpa T1c vs static (−0,008 [−0,014; −0,001]) dan rata-rata dengan T1c vs post-expert dan static (−0,010). ResNet-34: tidak ada pola yang gagal dan tidak ada IK seluruhnya di bawah 0. (3) Gambar: bug `curve_test.png` diperbaiki (`src/eval/figures.py` menyaring method `proposed` padahal `curve.csv` memakai `proposed_sweep`, sehingga gambar kosong) dan titik nilai operasional ditandai; grafik EDA (01b), notebook 09, 11, dan 13 disimpan sebagai PNG di `outputs/figures/{eda,backbone}/` lewat `src.nb.save_show`; kurva training Tahap 2 dan Tahap 3 final model dibuat `src/eval/training_curves.py` (notebook 13 bagian 7). WCE train Tahap 2 tidak direkam saat pemilihan epoch, jadi run inner diulang dari feature cache dengan seed sama; kurva validasinya identik dengan `epochs.json` (selisih 0).
50. **Biaya nested CV terukur** (25 November 2026). Supaya AUC nested CV punya pasangan biaya yang juga terukur, model `final` kelima outer fold diukur masing-masing pada 99 pasien ujinya sendiri dengan nilai operasional outer fold itu (`--outer o` di `src/cost/latency.py` dan `flops.py`, image_outer otomatis = o; hasil di `outputs/results/{backbone}/cost_outer/`, CSV final model tidak tersentuh). Notebook 11 menggabungkannya per pola dan menyimpan `cost_nested_vs_auc.csv` (AUC nested CV, jumlah expert, latency, GFLOPs, plus latency final model). Jumlah expert saat pengukuran sama dengan prediksi nested CV (selisih maks 0,000 DINOv2, 0,006 ResNet-34). Rata-rata jumlah expert di `latency.py` kini per pasien, bukan per batch (batch terakhir 3 pasien; final model tidak terpengaruh karena jumlah expert-nya bulat). DINOv2, kondisi lengkap: Top-p 1,58 expert, 33,4 ms vs pembanding 78,5 ms (2,35×), GFLOPs 2,54×; per outer fold 1 / 1 / 2 / 2,89 / 1 expert (rasio 3,6 / 3,6 / 1,9 / 1,3 / 3,6×); rata-rata 15 pola 25,1 vs 42,1 ms (1,68×), GFLOPs 1506 vs 2767 (1,84×); pola satu modalitas 0,92×. ResNet-34, kondisi lengkap: Top-p 2,56 expert, 16,5 vs 24,0 ms (1,46×), GFLOPs 1,56×; rata-rata 15 pola 11,7 vs 13,1 ms (1,12×), GFLOPs 1,32×; pada sebagian pola dua modalitas dan semua pola satu modalitas Top-p lebih lambat (0,80–0,96×). Latency mengikuti jumlah expert hampir linear (DINOv2 sekitar 21,7 ms untuk 1 expert ditambah sekitar 19,5 ms per expert berikutnya). Final model DINOv2 (selalu 1 expert) lebih hemat daripada rata-rata nested CV (21,6 ms, 3,6×); final model ResNet-34 (3 expert) lebih mahal (19,9 ms, 1,2×).

---

## 23. Perubahan dari versi 24 September 2026

| Bagian | Versi lama | Sekarang | Alasan |
|---|---|---|---|
| Penomoran tahap | Stage 0/1/2 | Tahap 1/2/3 | Mengikuti Tabel 3.4 proposal |
| Pre-Execution Gating | Arm tersendiri di badan dokumen | Dihapus; setara `p = 1,0` | Keputusan 23 September, belum diterapkan ke badan dokumen |
| Fusion | Logit, `o = Σ w'_i e_i` | Feature expert + fusion head | Pers. (2.28) proposal |
| Entropy | Peringatan agar memakai `H(w̄)` | `+β · H̄` | Pers. (2.35) proposal |
| Curriculum | Belum terdefinisi | Definisi operasional §9.3 | Diperlukan untuk kode |
| Metrik | Termasuk ECE, Brier, AUPRC | AUC, precision, recall, macro F1, balanced accuracy | Calibration dicabut pembimbing; AUPRC tidak di proposal |
| Modul kode | `dispatch.py`, `calibration.py`, `call_threshold.py` | Dihapus / diganti `decision_rules.py` | Tidak ada lagi di rancangan |
| LoRA | Bertentangan: opsional di §20, dicabut di tabel keputusan | Sensitivity analysis `[L]`, prioritas terakhir | Keputusan penulis 13 Oktober 2026 |
| Detail kode | Banyak yang belum ditetapkan | Ditetapkan dan ditandai `[K]` | Supaya kode dapat ditulis tanpa menebak |
| Jumlah anchor | 16 × jarak 3 | 28 × jarak 3 | Cek cakupan tumor, §3.1 (13 Oktober 2026: 24); EDA notebook 01b, §22 butir 46 (19 November 2026: 28) |
| Desain evaluasi | Nested 5-fold, validation per fold, 3 seed | Holdout 64/16/20 + 5-fold CV di train, 1 seed | Pemilihan lebih stabil; memungkinkan LoRA (13 Oktober 2026) |
| Backbone utama | DINOv2 frozen | Frozen atau LoRA per modalitas, dipilih lewat CV | Spesialisasi expert terbatas pada backbone bersama (13 Oktober 2026) |
| Router | Slice pusat, average pooling, tanpa supervisi kegunaan | 6 anchor, avg+max pooling, loss kegunaan expert, lr_router ≥ 1e-4 | Router v1 tidak adaptif (14 Oktober 2026) |
| Margin nilai operasional | 0,05 | 0,01 | 0,05 selalu menghasilkan 1 expert (14 Oktober 2026) |
| Target loss kegunaan | Logit expert Tahap 2 pada pasien train-nya sendiri | Logit expert cross-fit (5 inner fold, epoch tetap) | Router v2 menghafal kecocokan data train (3 November 2026) |
