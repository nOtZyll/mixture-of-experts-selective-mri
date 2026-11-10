"""§13.1-13.2 Metrik dan agregasi (satu seed).

Set 'test' : prediksi model refit tiap outer fold pada pasien ujinya, digabung (hasil utama, seluruh pasien).
Set 'inner': prediksi out-of-fold inner CV (hanya untuk pemilihan; satu pasien muncul di beberapa outer fold).
Setiap metrik dilaporkan sebagai nilai titik; AUC disertai IK 95% bootstrap (pasien sebagai unit resampling).
Rata-rata 15 pola: metrik dihitung per pola lalu dirata-ratakan; IK-nya dari bootstrap pasien yang sama
untuk seluruh pola sekaligus.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import (balanced_accuracy_score, f1_score, precision_recall_fscore_support,
                             roc_auc_score)

from src import paths
from src.config import CFG, MODALITIES

METRICS = ["auc", "precision_0", "recall_0", "f1_0", "precision_1", "recall_1", "f1_1",
           "macro_f1", "balanced_accuracy"]
S_COLS = [f"S_{m}" for m in MODALITIES]
W_COLS = [f"w_{m}" for m in MODALITIES]
N_BOOT = CFG["eval"]["n_bootstrap_ci"]


def load_predictions(backbone: str, split_set: str, method: str) -> pd.DataFrame:
    df = pd.read_parquet(paths.predictions_file(backbone, split_set, method))
    if "pattern" in df:
        df["pattern"] = df["pattern"].astype(str).str.zfill(len(MODALITIES))
    df.insert(0, "method", method)
    return df


def classification_metrics(y, prob1, thr: float = CFG["eval"]["class_threshold"]) -> dict:
    y = np.asarray(y).astype(int)
    prob1 = np.asarray(prob1, dtype=float)
    pred = (prob1 >= thr).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return {
        "auc": roc_auc_score(y, prob1),
        "precision_0": p[0], "recall_0": r[0], "f1_0": f[0],
        "precision_1": p[1], "recall_1": r[1], "f1_1": f[1],
        "macro_f1": f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
    }


def auc_rows(y: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """AUC per baris (Mann-Whitney, rank rata-rata untuk ties). y, scores: (..., N)."""
    r = rankdata(scores, axis=-1)
    pos = y == 1
    n1 = pos.sum(-1)
    n0 = y.shape[-1] - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((r * pos).sum(-1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def bootstrap_idx(n: int, n_boot: int = N_BOOT, seed: int = CFG["seeds"]["bootstrap"]) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def auc_ci(y: np.ndarray, S: np.ndarray, idx: np.ndarray, chunk: int = 500):
    """S: (P, N) skor per pola. Kembalian (titik, bawah, atas) untuk rata-rata AUC atas P pola."""
    point = float(np.mean(auc_rows(y[None], S)))
    vals = []
    for c in range(0, len(idx), chunk):
        ib = idx[c: c + chunk]
        yb = y[ib]                                                # (b, N)
        vals.append(np.mean([auc_rows(yb, S[p][ib]) for p in range(S.shape[0])], axis=0))
    v = np.concatenate(vals)
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return point, float(lo), float(hi)


def _pivot(g: pd.DataFrame):
    """Baris per pasien, kolom per pola; pola yang seluruhnya NaN dibuang."""
    P = g.pivot_table(index="pid", columns="pattern", values="prob1", dropna=False)
    P = P.loc[:, P.notna().all(axis=0)]
    y = g.drop_duplicates("pid").set_index("pid")["y"].loc[P.index].to_numpy()
    return P, y


def group_metrics(df: pd.DataFrame, group_cols: list, ci: bool = True) -> pd.DataFrame:
    """Satu baris per kelompok (biasanya termasuk 'pattern'). Baris prob1 NaN dibuang."""
    rows = []
    for keys, g in df.groupby(list(group_cols), sort=True, dropna=False):
        g = g.dropna(subset=["prob1"])
        if g.empty or g["y"].nunique() < 2:
            continue
        assert not g["pid"].duplicated().any(), f"pasien ganda dalam satu kelompok {keys}"
        m = classification_metrics(g["y"], g["prob1"])
        m["n"] = len(g)
        m["mean_experts"] = g[S_COLS].sum(axis=1).mean() if set(S_COLS) <= set(g.columns) else np.nan
        if ci:
            y = g["y"].to_numpy()
            _, m["auc_low"], m["auc_high"] = auc_ci(y, g["prob1"].to_numpy()[None], bootstrap_idx(len(y)))
        rows.append({**dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,))), **m})
    return pd.DataFrame(rows)


def mean_over_patterns(df: pd.DataFrame, group_cols: list, ci: bool = True) -> pd.DataFrame:
    """Metrik per pola lalu dirata-ratakan atas pola yang tersedia; IK AUC dari bootstrap pasien bersama."""
    rows = []
    for keys, g in df.groupby(list(group_cols), sort=True, dropna=False):
        P, y = _pivot(g)
        if P.shape[1] == 0 or len(np.unique(y)) < 2:
            continue
        per = [classification_metrics(y, P[p].to_numpy()) for p in P.columns]
        m = {k: float(np.mean([d[k] for d in per])) for k in METRICS}
        gg = g[g["pattern"].isin(P.columns)]
        m["mean_experts"] = gg[S_COLS].sum(axis=1).mean() if set(S_COLS) <= set(gg.columns) else np.nan
        m["n"], m["n_patterns"] = len(y), P.shape[1]
        if ci:
            _, m["auc_low"], m["auc_high"] = auc_ci(y, P.to_numpy().T, bootstrap_idx(len(y)))
        rows.append({**dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,))), **m})
    return pd.DataFrame(rows)
