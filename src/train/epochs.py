"""Pemilihan jumlah epoch dari kurva loss inner CV (pengganti early stopping per run).

Early stopping per run memakai satu set kecil (13-16 pasien kelas 0) sehingga titik berhentinya acak
(epoch terbaik 0-43 untuk modalitas yang sama), dan pada rancangan lama set itu sekaligus set evaluasi.
Di sini setiap run inner melatih sampai max_epochs sambil merekam loss fold evaluasinya. Kurva kelima fold
digabung (rata-rata berbobot jumlah pasien = loss rata-rata seluruh pasien dev), dihaluskan rata-rata
bergerak, lalu epoch dengan loss terendah dipilih. Jumlah epoch itu dipakai TETAP untuk run inner (prediksi
out-of-fold) dan untuk refit di seluruh dev.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d

from src.config import CFG

WINDOW = int(CFG["epoch_selection"]["smooth_window"])


def pooled_curve(curves, sizes) -> np.ndarray:
    """curves: (F, E) loss per epoch tiap fold; sizes: (F,) jumlah pasien eval. Kembalian (E,)."""
    curves, sizes = np.asarray(curves, dtype=float), np.asarray(sizes, dtype=float)
    assert curves.ndim == 2 and len(curves) == len(sizes), "bentuk kurva tidak cocok"
    return (curves * sizes[:, None]).sum(0) / sizes.sum()


def smooth(curve, window: int = WINDOW) -> np.ndarray:
    curve = np.asarray(curve, dtype=float)
    return curve if window <= 1 else uniform_filter1d(curve, size=window, mode="nearest")


def choose_epochs(curves, sizes, min_index: int = 0, window: int = WINDOW) -> dict:
    """Indeks epoch terbaik (0-based) pada kurva gabungan yang dihaluskan, mulai min_index.

    Kembalian: epochs = indeks + 1 (jumlah epoch yang dilatih), value = loss halus di titik itu,
    pooled / smoothed = kurva lengkap, at_cap = True bila terpilih epoch terakhir (max_epochs mungkin kurang).
    """
    pooled = pooled_curve(curves, sizes)
    sm = smooth(pooled, window)
    if not 0 <= min_index < len(sm):
        raise ValueError(f"min_index {min_index} di luar kurva sepanjang {len(sm)}")
    best = min_index + int(np.argmin(sm[min_index:]))
    return {"epochs": best + 1, "index": best, "value": float(sm[best]), "raw_value": float(pooled[best]),
            "pooled": pooled.tolist(), "smoothed": sm.tolist(), "at_cap": best == len(sm) - 1}
