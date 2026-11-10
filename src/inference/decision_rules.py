"""§12 Aturan keputusan atas bobot routing w. HANYA untuk inference metode yang diusulkan.

Semua aturan bekerja pada himpunan modalitas tersedia A = {i : c_i = 1} dan mengembalikan
S (B, 4) bool. Modul ini tidak boleh diimpor oleh src/train/ maupun src/tune/.
"""
import numpy as np
import torch

from src.config import CFG

REFERENCE_VALUE = {"top_p": 1.0, "top_k": 4, "threshold": 0.0}   # setara menjalankan seluruh expert
RULES = ("top_p", "top_k", "threshold")


def _masked_order(w, c):
    """Urutan menurun; modalitas tidak tersedia diberi -1 sehingga selalu di belakang."""
    wm = w.float().masked_fill(c == 0, -1.0)
    return wm, wm.argsort(dim=-1, descending=True)


def mask_from_order(order: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """S[b, order[b, r]] = True untuk peringkat r < m[b]."""
    ranks = torch.arange(order.shape[-1], device=order.device).expand_as(order)
    take = ranks < m.unsqueeze(-1)
    return torch.zeros_like(take).scatter(-1, order, take)


def top_p(w, c, p, eps=1e-6):
    """Pers. 2.26: himpunan terkecil (urut bobot menurun) dengan jumlah bobot >= p."""
    wm, order = _masked_order(w, c)
    cum = wm.gather(-1, order).clamp_min(0).cumsum(-1)
    m = (cum < p - eps).sum(-1) + 1
    m = torch.minimum(m, c.sum(-1).long())            # tidak melebihi jumlah tersedia
    return mask_from_order(order, m)


def top_k(w, c, k):
    """Pers. 2.24: k bobot terbesar, dibatasi jumlah modalitas tersedia."""
    _, order = _masked_order(w, c)
    m = torch.clamp(c.sum(-1).long(), max=int(k))
    return mask_from_order(order, m)


def threshold(w, c, tau):
    """Pers. 2.25: w_i >= tau. Penjaga himpunan kosong: expert berbobot terbesar tetap dijalankan."""
    wm, _ = _masked_order(w, c)
    S = (w.float() >= tau) & c.bool()
    empty = S.sum(-1) == 0
    if empty.any():
        S[empty, wm[empty].argmax(-1)] = True
    return S


_FN = {"top_p": top_p, "top_k": top_k, "threshold": threshold}


def select(rule: str, w, c, value) -> torch.Tensor:
    return _FN[rule](w, c, value)


def grid(rule: str) -> list:
    g = CFG["decision_rules"][rule]
    if rule == "top_k":
        return [int(v) for v in g]
    n = int(round((g["stop"] - g["start"]) / g["step"])) + 1
    return [round(float(v), 4) for v in np.linspace(g["start"], g["stop"], n)]
