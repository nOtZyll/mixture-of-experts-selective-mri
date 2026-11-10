"""§9.2 Entropy routing.

Loss memakai H̄ (rata-rata entropy tiap pasien, Pers. 2.30-2.31) dengan tanda POSITIF dan α = 0
(Pers. 2.35). H(w̄) hanya untuk diagnostik collapse (§16).
"""
import torch


def entropy_per_patient(w, c, eps=1e-12):
    """Pers. 2.30, hanya modalitas tersedia. (B,)"""
    return -(w * torch.log(w.clamp_min(eps)) * c.to(w.dtype)).sum(dim=-1)


def mean_patient_entropy(w, c, eps=1e-12):
    """H̄, Pers. 2.31."""
    return entropy_per_patient(w, c, eps).mean()


def entropy_of_mean_weight(w, eps=1e-12):
    """H(w̄): entropy dari rata-rata bobot. BUKAN untuk loss."""
    wbar = w.mean(dim=0)
    return -(wbar * torch.log(wbar.clamp_min(eps))).sum()


def entropy_regularized_loss(l_wce, w, c, beta: float):
    """Pers. 2.35 dengan α = 0: L_WCE + β · H̄."""
    return l_wce + beta * mean_patient_entropy(w.float(), c)
