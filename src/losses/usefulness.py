"""§9.4 Supervisi kegunaan expert untuk router (versi 2, hanya metode yang diusulkan).

Target per pasien dari expert Tahap 2 yang frozen: q_i ∝ p_i(y)^(1/τ) pada modalitas tersedia, dengan p_i(y)
probabilitas kelas sebenarnya dari expert i. Loss = cross-entropy antara q dan bobot router w (hanya modalitas
tersedia). Router dengan demikian belajar menilai kegunaan tiap modalitas SEBELUM expert dijalankan;
target hanya dipakai saat training (butuh label), tidak pernah saat inference.

Logit e berasal dari expert cross-fit yang tidak pernah melihat pasien itu (v3, src.train.usefulness_targets);
pada v2 dipakai expert Tahap 2 pada pasien train-nya sendiri, sehingga router menghafal kecocokan data train.
τ dan bobot λ dicari oleh TPE.
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def usefulness_target(e: torch.Tensor, y: torch.Tensor, c: torch.Tensor, tau: float) -> torch.Tensor:
    """e: logit expert (B, 4, 2); y: (B,); c: (B, 4). Kembalian q (B, 4), nol pada modalitas tidak tersedia."""
    logp = F.log_softmax(e.float(), dim=-1)                                   # (B, 4, 2)
    logp_y = logp.gather(-1, y.view(-1, 1, 1).expand(-1, e.shape[1], 1)).squeeze(-1)   # (B, 4)
    s = (logp_y / tau).masked_fill(c == 0, float("-inf"))
    return torch.softmax(s, dim=-1)


def usefulness_loss(w: torch.Tensor, q: torch.Tensor, c: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Cross-entropy H(q, w) atas modalitas tersedia, rata-rata per pasien."""
    return -(q * torch.log(w.float().clamp_min(eps)) * c.to(w.dtype)).sum(dim=-1).mean()
