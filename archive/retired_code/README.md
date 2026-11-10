# Kode yang tidak lagi dipakai pipeline

Dipindahkan 5 November 2026 saat pipeline diganti ke nested CV dengan backbone DINOv2 frozen saja.

- `stage2_lora.py`: Tahap 2 dengan LoRA per modalitas (backbone `dinov2_lora`), rancangan holdout lama.
- `select_backbone.py`: pemilihan backbone frozen vs LoRA lewat CV, rancangan holdout lama.

Keduanya memakai antarmuka split lama (`get_run(splits, run)`) sehingga tidak berjalan dengan kode sekarang.
`src/models/lora.py` tetap di tempat sebagai modul pustaka (diuji `tests/test_backbone_frozen.py`).
