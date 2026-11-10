# context.md — Arah Utama Penelitian

Dokumen ini adalah **source of truth** untuk arah penelitian. Jika ada konflik antara dokumen lain dan dokumen ini, keputusan di sini harus diikuti.

`technical.md` hanya menjelaskan bagaimana arah penelitian ini diimplementasikan. Ia tidak boleh mengubah rumusan masalah, tujuan, novelty, atau scope penelitian.

---

## 1. Fokus penelitian

### Judul

> **Mixture-of-Experts dengan Selective Expert Execution Berbasis Pre-Execution Routing untuk Klasifikasi Glioma dari Citra MRI Multimodal**

Direvisi 20 September 2026 atas saran pembimbing, menggantikan judul yang dikunci 12 September 2026 ("Mixture-of-Experts dengan Pemanggilan Expert Selektif Berbasis Routing Pra-Eksekusi untuk Klasifikasi Derajat Glioma dari Citra MRI Multimodal"). Tiga perubahannya: istilah teknis dibiarkan berbahasa Inggris, kata "pemanggilan" dibuang, dan kata "derajat" dilepas sehingga tugasnya cukup disebut klasifikasi glioma. Strukturnya tetap disengaja: inti frasa adalah **"Selective Expert Execution"** — bagian yang menjadi kebaruan — sedangkan **"Berbasis Pre-Execution Routing"** turun menjadi keterangan karena routing pra-eksekusi sendiri sudah ada di literatur (§4.2). Jangan membalik urutan ini saat menulis, karena membalikkannya berarti menaruh sorotan pada bagian yang bukan kontribusi. Judul tidak lagi menyebut "derajat", sehingga definisi tugas dua kelas (derajat 2–3 melawan derajat 4) wajib muncul lebih awal di Bab 1 dan tetap ditulis di Bab 3 (Tabel definisi variabel); rumusan masalah tetap memakai kata "derajat" karena di sana justru harus spesifik.

Judul ini tidak memuat kata "efisien" dan tidak memuat "modalitas tidak lengkap". Keduanya sengaja dihindari: penghematan wall-clock tidak konsisten di seluruh threshold, dan missing modality hanyalah kondisi evaluasi (§3), bukan tujuan penelitian.

Catatan istilah: "Pre-Execution Routing" pada judul merujuk pada mekanismenya, sedangkan **Pre-Execution Gating** adalah nama lengan pembanding untuk arsitektur yang sama tanpa seleksi expert saat inference (§9). Keduanya konsisten — metode yang diusulkan memang dibangun di atas arsitektur itu.

### Task dan data

Penelitian ini membahas klasifikasi glioma grade dari MRI multimodal menggunakan empat sekuens:

- T1
- T1c
- T2
- FLAIR

Task klasifikasi:

> **WHO grade 2–3 vs WHO grade 4**

Jangan menulis task sebagai "LGG vs GBM", karena tidak semua tumor grade 4 pada klasifikasi WHO 2021 adalah glioblastoma. Sebagian grade 4 merupakan astrocytoma IDH-mutant grade 4.

Dataset utama:

> **UCSF-PDGM dari TCIA**

Penelitian menggunakan satu dataset dan tidak melakukan external validation.

---

## 2. Masalah penelitian

Empat modalitas MRI tidak selalu memberikan informasi yang sama untuk setiap pasien. Dalam kondisi tertentu, suatu modalitas dapat memberikan informasi yang lebih berguna daripada modalitas lain.

Pada MoE berbasis modalitas, setiap modalitas dapat memiliki expert sendiri dan router dapat menentukan bobot kontribusinya. Namun, jika semua expert tetap dijalankan, expert yang akhirnya mendapat bobot rendah tetap menimbulkan computational cost.

Masalah yang ingin diteliti adalah:

> **Bagaimana memanfaatkan routing sebelum expert execution sehingga model dapat menjalankan expert yang paling berguna saja, tanpa kehilangan performa klasifikasi secara bermakna?**

Pendekatan ini juga perlu mampu bekerja ketika sebagian modalitas tidak tersedia.

Poin penting:

- Missing modality **bukan novelty utama**.
- Availability masking **bukan novelty utama**.
- Input-conditioned routing **bukan novelty utama**.
- MoE dengan expert per modalitas **bukan novelty utama**.
- Conditional computation secara umum **bukan konsep yang baru**.

Fokus penelitian adalah **menentukan expert mana yang perlu dijalankan sebelum expert tersebut dieksekusi**, pada modality-based MoE untuk multimodal MRI.

---

## 3. Ide metode yang diusulkan

### Prinsip

Pada MoE yang umum dipakai sekarang, routing menentukan **seberapa besar kontribusi** tiap expert. Seluruh expert tetap dijalankan, lalu bobot routing dipakai untuk menimbang hasilnya.

Penelitian ini mengusulkan routing yang menentukan **apakah expert dijalankan sama sekali**:

> Model menilai kegunaan tiap modalitas terlebih dahulu, lalu hanya menjalankan expert yang dinilai berguna untuk pasien tersebut.

Metode ini **tidak diberi nama khusus** — lihat §12. Sepanjang naskah cukup disebut "metode yang diusulkan", dan dijelaskan lewat cara kerjanya.

Pembedaan dua tingkat routing berikut menjadi dasar seluruh argumen kebaruan di §5:

| | Routing tingkat kontribusi | Routing tingkat eksekusi |
|---|---|---|
| Yang ditentukan router | Besar kontribusi tiap expert | Expert mana yang dijalankan |
| Expert yang dieksekusi | Semua yang tersedia | Hanya yang terpilih |
| Contoh | MoME (paper 01), Saueressig dkk. (paper 11) | Metode yang diusulkan |

### Urutan kerja

Metode yang diusulkan bekerja dalam urutan berikut:

```text
Modalitas yang tersedia
        ↓
Pre-execution router
        ↓
Routing weight untuk setiap modalitas
        ↓
Menentukan expert yang perlu dijalankan
        ↓
Expert terpilih dieksekusi
        ↓
Output expert digabungkan
        ↓
Prediksi grade
```

Perbedaan penting dari routing biasa:

```text
Conventional routing:
input → semua expert → router/fusion

Proposed:
input → router → pilih expert → jalankan expert terpilih → fusion
```

Dengan demikian, keputusan routing tidak hanya menentukan **berapa besar kontribusi expert**, tetapi juga dapat menentukan **apakah expert tersebut perlu dieksekusi**.

### Cara keputusan "berguna" diambil

Penilaian berguna atau tidak diwujudkan lewat **aturan keputusan** atas bobot routing. Aturan utama yang dipakai adalah **Top-p**: bobot diurutkan menurun, lalu dijalankan himpunan expert terkecil yang massa bobotnya mencapai `p`. Aturan ini menyesuaikan jumlah expert dengan bentuk sebaran bobot — pada pasien dengan satu modalitas dominan ia berhenti lebih cepat, pada pasien yang ambigu ia otomatis memperluas himpunan expert.

Dua aturan lain disertakan sebagai pembanding dalam sweep yang sama: Top-k (skema kanonik sparse MoE) dan threshold tetap. Rinciannya di `technical.md` §7–§8.

Aturan keputusan adalah **wujud teknis** dari prinsip di atas, bukan mekanisme yang berdiri sendiri, dan bukan kontribusi tersendiri — Top-p sudah ada di literatur MoE.

Urutan penyajian ini jangan dibalik di naskah. Prinsip lebih dulu, aturan keputusan sebagai cara mewujudkannya. Menempatkan Top-p atau threshold sebagai pembuka membuat kontribusi terbaca sebagai penyetelan hyperparameter, padahal yang diusulkan adalah cara kerja routing-nya.

### Dua kondisi yang harus dapat ditangani

#### Semua modalitas tersedia

Misalnya:

```text
T1 + T1c + T2 + FLAIR
```

Model tetap tidak wajib menjalankan keempat expert.

Jika router memberikan bobot sangat rendah kepada T2, misalnya, expert T2 dapat dilewati karena massa bobot yang dibutuhkan sudah tercapai tanpa dirinya.

Artinya:

> **ketersediaan modalitas tidak berarti semua modalitas harus digunakan.**

Model berusaha menggunakan informasi yang paling berguna untuk pasien tersebut.

#### Sebagian modalitas missing

Misalnya:

```text
T1 + T1c + FLAIR
T2 = missing
```

Router hanya mempertimbangkan modalitas yang tersedia. Expert T2 tidak dapat dipanggil karena memang tidak ada inputnya.

Tujuannya adalah agar model tetap dapat memilih informasi terbaik dari modalitas yang tersedia.

Dalam penelitian ini, missing modality diperlakukan sebagai salah satu kondisi evaluasi, bukan sebagai satu-satunya tujuan metode.

---

## 4. Posisi terhadap penelitian sebelumnya

Beberapa bagian dari rancangan awal tidak lagi dianggap sebagai novelty setelah paper inti diperiksa kembali.

### 4.1 MoE per modalitas

MoME (paper 01, IEEE TMI 2025) sudah menggunakan modality-specific experts pada MRI.

Jadi penelitian ini tidak mengklaim sebagai penelitian pertama yang menggunakan expert berbeda untuk setiap modalitas.

### 4.2 Input-conditioned routing

Saueressig dkk. (paper 11, npj Precision Oncology 2026) sudah menggunakan router yang menghasilkan bobot berdasarkan representasi input.

Jadi penelitian ini tidak mengklaim bahwa input-conditioned routing adalah hal baru.

### 4.3 Availability-aware routing

MoME+ juga menggunakan informasi ketersediaan modalitas dalam dispatch dan gating.

Jadi penggunaan availability vector bukan novelty.

### 4.4 Conditional computation

Sparse MoE dan conditional computation sudah lama menggunakan prinsip bahwa tidak semua expert harus dijalankan untuk setiap input.

Jadi conditional computation secara umum bukan novelty.

### 4.5 Missing modality

Literatur missing modality umumnya menggunakan salah satu dari beberapa pendekatan:

- melatih model untuk berbagai kombinasi modalitas,
- membuat kembali modalitas yang hilang,
- latent-space fusion,
- atau dispatch/imputation.

Karena itu, penelitian ini tidak mengklaim bahwa missing-modality handling adalah research gap yang belum pernah diteliti.

---

## 5. Kebaruan dan kontribusi

Kebaruan penelitian harus ditulis secara hati-hati.

### Kebaruan utama

> **Penelitian ini mengusulkan penggunaan routing yang dihitung dari input untuk menentukan expert mana yang dijalankan pada modality-based MoE untuk klasifikasi multimodal MRI, sehingga expert yang modalitasnya tersedia pun dapat tidak dieksekusi apabila kontribusinya dinilai kecil.**

Anak kalimat terakhir itu yang memikul seluruh beban kebaruan. Dua hal berikut **bukan** bagian dari klaim:

- melewati expert karena modalitasnya tidak tersedia — konsekuensi trivial dari availability masking, tidak membutuhkan router sama sekali;
- menghitung routing dari input sebelum expert dijalankan — sudah dilakukan Saueressig dkk. (paper 11).

Yang belum ditemukan pada penelusuran literatur adalah menyambungkan keduanya, yaitu memakai bobot pra-eksekusi untuk **membatalkan eksekusi expert yang modalitasnya ada**. Pada dua karya terdekat, bobot routing hanya menimbang kontribusi dan seluruh expert yang tersedia tetap dijalankan — paper 11 menyatakan "both modalities are processed by both expert networks", sedangkan dispatch network pada paper 01 justru mengisi modalitas yang hilang supaya seluruh expert tetap dapat dijalankan.

Hal yang kemudian diuji adalah apakah mekanisme tersebut dapat:

1. mempertahankan performa klasifikasi,
2. mengurangi jumlah expert yang dieksekusi,
3. mengurangi inference cost aktual,
4. dan tetap memilih informasi yang berguna ketika hanya sebagian modalitas tersedia.

### Batas klaim

Jangan mengatakan:

> "Metode pertama yang menggunakan input-conditioned routing."

Jangan mengatakan:

> "Metode pertama yang menggunakan availability-aware routing."

Jangan mengatakan:

> "Metode pertama yang menggunakan conditional computation."

Jangan mengatakan:

> "Metode pertama yang melewati expert ketika modalitasnya tidak tersedia."

Jangan mengatakan:

> "Belum pernah ada metode seperti ini."

Jika penelusuran literatur tidak menemukan metode yang sama persis, gunakan:

> **"Belum ditemukan pada penelusuran literatur yang dilakukan."**

Klaim kebaruan harus tetap dibatasi pada kombinasi mekanisme dan konteks penelitian yang benar-benar didukung.

---

## 6. Rumusan masalah / Research Questions

**Rumusan masalah hanya tiga. Jangan menambah RQ baru di dokumen lain.**

### RQ1 — Cara kerja metode

> **Bagaimana cara kerja metode yang diusulkan dalam menentukan expert mana yang perlu dijalankan untuk tiap pasien pada klasifikasi glioma grade menggunakan MRI multimodal?**

RQ1 membahas mekanisme metode, termasuk:

- bagaimana router membaca input,
- bagaimana availability modalitas digunakan,
- bagaimana routing weight dihasilkan,
- bagaimana expert dipilih,
- bagaimana expert yang tidak dipilih dilewati,
- bagaimana output expert terpilih digabungkan,
- dan bagaimana mekanisme tersebut bekerja pada kondisi modalitas lengkap maupun missing.

Analisis tentang distribusi routing weight, variasi routing antar pasien, dan perilaku router merupakan **diagnostic analysis untuk RQ1**, bukan RQ tambahan.

### RQ2 — Performa metode

> **Bagaimana performa metode yang diusulkan dalam melakukan klasifikasi glioma grade pada berbagai kondisi ketersediaan modalitas?**

RQ2 mencakup:

- kondisi seluruh modalitas tersedia,
- kondisi sebagian modalitas missing,
- performa klasifikasi,
- calibration,
- dan hubungan performa dengan jumlah expert yang dieksekusi.

Sweep aturan keputusan (Top-p, Top-k, threshold tetap) merupakan eksperimen untuk menjawab RQ2, bukan RQ tersendiri.

### RQ3 — Perbandingan dengan pendekatan yang umum digunakan

> **Bagaimana performa metode yang diusulkan dibandingkan dengan pendekatan yang umum digunakan dalam klasifikasi multimodal MRI dan penanganan missing modality?**

RQ3 membandingkan metode yang diusulkan dengan baseline yang relevan, termasuk:

- concatenation fusion,
- post-expert gating,
- static-weight gating,
- single-modality baseline.

Pre-Execution Gating **tidak dihitung sebagai baseline RQ3** — ia adalah arsitektur dasar metode yang diusulkan (lihat §9), dipakai untuk mengisolasi efek threshold, bukan untuk dibandingkan sebagai pendekatan lain. Dispatch/imputation juga tidak dimasukkan sebagai baseline (lihat §9) — keputusan ini mempersempit RQ3 pada perbandingan yang benar-benar diperlukan, tanpa menambah satu arsitektur pembanding lagi yang butuh training penuh terpisah.

Perbandingan tidak hanya melihat performa klasifikasi, tetapi juga inference cost jika memang relevan untuk metode yang mengurangi expert execution.

---

## 7. Hipotesis

Hipotesis tidak boleh menggantikan tiga RQ di atas.

Hipotesis digunakan hanya sebagai dugaan yang akan diuji melalui eksperimen.

### H1

Metode yang diusulkan dapat mengurangi jumlah expert yang dieksekusi pada sebagian kasus, sementara performa klasifikasi tetap berada dalam margin non-inferioritas yang telah ditetapkan.

### H2

Pengurangan expert yang dieksekusi dapat memberikan pengurangan inference cost aktual dibandingkan metode yang selalu menjalankan seluruh expert.

### H3

Metode yang diusulkan dapat mempertahankan performa yang sebanding atau lebih baik dibandingkan baseline yang relevan pada kondisi modalitas lengkap maupun missing.

Margin non-inferioritas harus ditentukan sebelum melihat hasil test.

---

## 8. Dataset dan task

Dataset adalah UCSF-PDGM dari TCIA.

Paper sumber melaporkan:

- 501 pasien.
- Grade 2: 56.
- Grade 3: 43.
- Grade 4: 402.
- Data berasal dari satu institusi.
- Akuisisi menggunakan scanner 3T selama 2015–2021.
- Dataset memiliki 11 sekuens per pasien.
- Data sudah co-registered ke 1 mm isotropic.
- Data sudah skull-stripped.

Enam studi follow-up memiliki ID dengan pola `_FU<n>d` dan dikeluarkan dari analisis utama.

Angka akhir setelah filtering harus dihitung langsung dari metadata yang digunakan. Jangan memakai 495 sebagai hasil final sebelum diverifikasi.

### Analisis subgroup

Status IDH digunakan sebagai variabel subgroup:

- IDH-mutant
- IDH-wildtype

IDH bukan target prediksi.

---

## 9. Rancangan umum eksperimen

Penelitian menggunakan empat metode pembanding untuk RQ3, satu arsitektur dasar yang bukan pembanding tersendiri, dan satu metode yang diusulkan:

| Metode | Fungsi |
|---|---|
| Concatenation Fusion | Baseline fusion, tanpa routing |
| Post-Expert Gating | Pembanding routing setelah expert |
| Static-Weight Gating | Pembanding routing adaptif vs bobot tetap |
| Single-Modality Baseline | Lower bound |
| **Metode yang diusulkan** | Hanya menjalankan expert yang dinilai berguna |

Pre-Execution Gating **bukan metode pembanding tersendiri**. Ia adalah arsitektur dasar yang menjadi checkpoint metode yang diusulkan — metode yang diusulkan memakai checkpoint Pre-Execution Gating yang sama persis, tanpa training ulang, hanya ditambah threshold saat inference:

```text
Pre-Execution Gating         = semua expert tersedia dijalankan
Metode yang diusulkan    = hanya expert yang dinilai berguna yang dijalankan
```

Pre-Execution Gating tetap dipakai untuk dua hal: (1) diagnostik RQ1 — perilaku router dipelajari dari model ini sebelum threshold diterapkan, dan (2) ablasi internal untuk mengisolasi efek threshold. Ia tidak dibandingkan sebagai pendekatan lain di RQ3.

Dispatch/imputation (mengisi modalitas hilang lalu tetap menjalankan seluruh expert) **tidak dimasukkan sebagai pembanding**. Alasannya bukan karena mekanismenya tidak relevan (lihat §4.5), melainkan karena membutuhkan satu konfigurasi training penuh terpisah tanpa menambah kejelasan pada perbandingan inti yang ingin dijawab RQ3: memangkas eksekusi expert vs pendekatan yang sudah mapan tanpa memangkas.

Dengan desain ini, pengaruh conditional execution dapat dipisahkan dari pengaruh perubahan arsitektur atau training.

---

## 10. Evaluasi utama

Evaluasi menggunakan stratified 5-fold cross-validation dengan satu kali split. Hyperparameter tuning dijalankan di dalam setiap fold memakai validation set fold tersebut (nested cross-validation dengan bagian dalam berupa satu validation set), lalu training final di setiap fold diulang dengan tiga seed training (0, 1, 2). Seed data splitting dan seed Optuna tetap. Metrik dihitung per seed dari prediksi out-of-fold lalu dilaporkan rata-rata ± SD (diperbarui 24 September 2026).

Pembagian dilakukan pada tingkat pasien.

Tidak boleh ada slice dari pasien yang sama berada di train dan validation/test.

Metrik:

- AUC sebagai metrik utama,
- AUPRC,
- precision,
- recall,
- F1 per class,
- macro F1,
- balanced accuracy,
- ECE,
- Brier score.

ECE dan Brier dilaporkan sebelum dan sesudah temperature scaling.

Semua 15 kombinasi modalitas non-kosong dievaluasi untuk melihat perilaku metode pada kondisi ketersediaan modalitas yang berbeda.

---

## 11. Evaluasi computational cost

Karena metode yang diusulkan memangkas eksekusi expert, computational cost adalah bagian penting dari evaluasi.

Yang diukur:

1. jumlah expert yang benar-benar dieksekusi,
2. batch-1 latency,
3. batched latency,
4. throughput jika tersedia,
5. overhead router.

Pengukuran harus menggunakan wall-clock time aktual, bukan hanya theoretical FLOPs.

Jika FLOPs berkurang tetapi wall-clock time tidak berkurang, hasil tersebut tetap dilaporkan.

---

## 12. Batas ruang lingkup

Penelitian tidak mencakup:

- segmentasi tumor,
- prediksi IDH, MGMT, atau 1p/19q,
- external validation,
- sparse top-k routing selama training,
- generative synthesis,
- pencarian backbone terbaik,
- biological interpretability,
- penggunaan tumor mask sebagai input.

Backbone utama:

> DINOv2 ViT-B/14 frozen

ResNet-34 frozen wajib dijalankan sebagai backbone kedua untuk sensitivity analysis — bukan
lagi kondisional terhadap ketersediaan compute. DINOv2 + LoRA tetap opsional, hanya
dijalankan sebagai sensitivity analysis tambahan jika compute memungkinkan.

### Penamaan — keputusan: metode tidak diberi nama

**Metode yang diusulkan tidak diberi nama khusus.** Keputusan diambil 12 September 2026 setelah beberapa kandidat nama ditimbang dan ditolak.

Sepanjang naskah, tulis **"metode yang diusulkan"**. Jelaskan metodenya lewat cara kerjanya, bukan lewat label. Nama PreCall-MoE dan seluruh kandidat lain **dicabut** — jangan dipakai lagi di dokumen mana pun.

Yang tetap boleh dan perlu dinamai adalah **metode pembanding**, karena tanpa nama tabel hasil tidak terbaca: Concatenation Fusion, Post-Expert Gating, Pre-Execution Gating, Static-Weight Gating, Single-Modality Baseline. Nama-nama ini deskriptif dan bukan merek, jadi tidak bermasalah.

Konsekuensi untuk judul: judul harus deskriptif, menyebut mekanisme lewat cara kerjanya. Ini lazim di jurnal Q1 bidang ini — misalnya "An integrated MRI-based diagnostic framework for glioma with incomplete imaging sequences" (npj Precision Oncology) dan "Missing-modality enabled multi-modal fusion architecture for medical data" (Journal of Biomedical Informatics) sama-sama tidak memberi merek pada metodenya.

Dua istilah yang **jangan** dipakai sebagai sinonim karena sudah bermakna lain di literatur: *expert choice routing* (Zhou dkk., NeurIPS 2022 — expert yang memilih token, untuk load balancing) dan *conditional computation* (payung umum, jauh lebih luas dari ini).

---

## 13. Aturan untuk dokumen teknis

`technical.md` harus mengikuti aturan berikut:

1. Rumusan masalah selalu hanya tiga RQ di dokumen ini.
2. Jangan membuat RQ baru dari eksperimen atau diagnostic analysis.
3. Sweep aturan keputusan adalah eksperimen, bukan RQ.
4. Router adaptivity adalah diagnostic analysis untuk RQ1, bukan RQ baru.
5. Missing modality adalah kondisi evaluasi, bukan tujuan tunggal penelitian.
6. Cost measurement adalah bagian evaluasi RQ2/RQ3, bukan RQ baru.
7. Semua baseline (Concatenation Fusion, Post-Expert Gating, Static-Weight Gating, Single-Modality Baseline) digunakan untuk menjawab RQ3. Pre-Execution Gating bukan baseline RQ3 — lihat §9.
8. Metode yang diusulkan tidak dilatih ulang; ia adalah Pre-Execution Gating dengan threshold saat inference.
9. Novelty harus tetap pada pembatalan eksekusi expert yang modalitasnya tersedia, dalam konteks modality-based MoE untuk multimodal MRI.
10. Jika implementasi belum pasti, beri tanda `[?]` dan jangan mengubah keputusan penelitian secara diam-diam.

---

## 14. Struktur naskah

Ditambahkan 17 September 2026 setelah mempelajari tiga skripsi senior S1 Teknologi Sains Data FTMM (lulus Juni 2026, folder `contoh skripsi/`). Bagian ini hanya mengatur susunan naskah, tidak mengubah rumusan masalah, kebaruan, maupun rancangan eksperimen di atas. Rinciannya ada di `writing.md` bagian 28.

1. **Susunan bab mengikuti template FTMM**, yaitu Pendahuluan, Tinjauan Pustaka, Metode Penelitian, Hasil dan Pembahasan, Kesimpulan dan Saran. Ketiga contoh menamai Bab III "Metodologi", tetapi yang dipakai tetap nama di template.
2. **Pembagian peran Bab 2 dan Bab 3.** Bab 2 memuat teori dan temuan orang lain, termasuk pemilihan komponen yang dasarnya perbandingan pustaka. Nilai parameter dan aturan rancangan sendiri (percentile clipping 1/99, aturan anchor slice, alasan group normalization pada router, peran ResNet-34 dan LoRA sebagai sensitivity analysis) ditulis di Bab 3.
3. **Bab 4 memakai urutan subbab Bab 3** (data → preprocessing → pembagian data → training → aturan keputusan → evaluasi dan perbandingan → biaya komputasi → diagnostik router → analisis kualitatif dan kesalahan), lalu ditutup subbab Diskusi.
4. **Bab 5 memuat satu butir kesimpulan untuk tiap RQ di §6**, dengan urutan RQ1, RQ2, RQ3. Tidak ada butir kesimpulan untuk hal yang bukan RQ.
5. **Keterbatasan dilacak dari awal sampai akhir.** Tiga keterbatasan utama, yaitu satu dataset tanpa external validation (§1), backbone frozen (§12), dan pengukuran biaya pada satu perangkat, muncul di Batasan Masalah, disebut lagi di Bab 3, dibahas di Diskusi, dan menjadi dasar Saran.
