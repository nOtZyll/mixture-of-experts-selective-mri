"""§9.3 Curriculum learning: urutan mudah -> sulit, pacing linear. β = 0 pada konfigurasi ini."""
import math

import torch
import torch.nn.functional as F

from src.config import CFG, M


@torch.no_grad()
def difficulty_scores(experts, h, y) -> torch.Tensor:
    """Rata-rata CE keempat expert Tahap 2 (frozen) per pasien. Hanya untuk pasien train."""
    _, e = experts(h)
    ce = torch.stack([F.cross_entropy(e[:, i].float(), y, reduction="none") for i in range(M)])
    return ce.mean(dim=0)


class LinearPacing:
    """Porsi data yang boleh dipakai pada epoch e (0-based): min(1, lam0 + (1 - lam0) e / E_c)."""

    def __init__(self, order: torch.Tensor, lam0: float = CFG["curriculum"]["lam0"],
                 E_c: int = CFG["curriculum"]["E_c"]):
        self.order, self.lam0, self.E_c = order, lam0, E_c

    def fraction(self, epoch: int) -> float:
        return min(1.0, self.lam0 + (1 - self.lam0) * epoch / self.E_c)

    def pool(self, epoch: int) -> torch.Tensor:
        return self.order[: math.ceil(self.fraction(epoch) * len(self.order))]
