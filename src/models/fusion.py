"""§6.2 availability masking + softmax, §6.4 fusion pada feature expert."""
import torch


def masked_softmax(s: torch.Tensor, c: torch.Tensor, T: float = 1.0) -> torch.Tensor:
    """Pers. 2.17-2.19. Bobot modalitas dengan c_i = 0 tepat 0. c selalu memuat minimal satu modalitas."""
    s = s.float().masked_fill(c == 0, float("-inf"))
    return torch.softmax(s / T, dim=-1)


def fuse(w: torch.Tensor, u: torch.Tensor, S: torch.Tensor, head) -> torch.Tensor:
    """Pers. 2.27-2.28: normalisasi ulang bobot di S, jumlah berbobot feature expert, lalu fusion head.

    w: (B, 4)  u: (B, 4, d_a)  S: (B, 4) bool
    """
    w_S = w.float() * S.float()
    w_tilde = w_S / w_S.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    u_fus = (w_tilde.unsqueeze(-1) * u.float()).sum(dim=1)
    return head(u_fus)
