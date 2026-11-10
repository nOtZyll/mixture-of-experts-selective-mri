# Laporan audit data (§2.4)

Dibuat 2026-10-13T11:59:10. Status keseluruhan: **LULUS**.

| # | Pemeriksaan | Status |
|---|---|---|
| 1 | load | lulus |
| 2 | counts | lulus |
| 3 | completeness | lulus |
| 4 | filenames | lulus |
| 5 | id_match | lulus |
| 6 | geometry | lulus |
| 7 | mask_identical | lulus |

## Jumlah

```json
{
  "n_metadata_rows": 501,
  "n_followup_metadata": 6,
  "n_study_folders": 501,
  "n_followup_folders": 6,
  "n_patients": 495,
  "grade": {
    "2": 56,
    "3": 43,
    "4": 396
  },
  "class": {
    "0": 99,
    "1": 396
  },
  "idh": {
    "wildtype": 392,
    "mutant": 103
  },
  "idh_raw": {
    "wildtype": 392,
    "IDH1 p.R132H": 54,
    "mutated (NOS)": 31,
    "IDH1 p.R132C": 8,
    "IDH1 p.R132G": 5,
    "IDH1 p.R132S": 2,
    "IDH2 p.R172K": 1,
    "IDH2 p.Arg172Trp": 1,
    "IDH1 p.Arg132His": 1
  }
}
```

## Geometri (butir 6)

- tidak ada anomali

## Brain mask (butir 7)

Diperiksa 495 dari 495 pasien lengkap; Dice minimum 0.2544 (tanpa anomali tercatat: 0.9994).

Anomali tercatat (tetap masuk analisis; common mask berupa irisan keempat modalitas):

- UCSF-PDGM-0016 (Dice 0.254): T1_bias tidak di-skull-strip (seluruh volume bukan nol); T1 mentah dan 3 modalitas lain normal. Dice 0.254
- UCSF-PDGM-0435 (Dice 0.989): mask T2/FLAIR berbeda ~1% voxel di tepi otak dari T1/T1c (juga pada berkas mentah). Dice 0.989
- UCSF-PDGM-0455 (Dice 0.990): mask keempat modalitas berbeda ~1% voxel di tepi otak (juga pada berkas mentah). Dice 0.990
