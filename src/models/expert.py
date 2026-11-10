"""§6.1 Expert per modalitas: adapter a_i (Linear + GELU) dan expert head g_i."""
import torch
import torch.nn as nn

from src.config import M


def aggregate_slices(feat: torch.Tensor) -> torch.Tensor:
    """Rata-rata feature K anchor menjadi satu feature pasien: (..., K, d) -> (..., d)  (§4)."""
    return feat.float().mean(dim=-2)


class Expert(nn.Module):
    def __init__(self, d: int, d_a: int = 256):
        super().__init__()
        self.adapter = nn.Sequential(nn.Linear(d, d_a), nn.GELU())   # a_i
        self.head = nn.Linear(d_a, 2)                                # g_i

    def forward(self, h):              # h: (B, d)
        u = self.adapter(h)            # feature expert u_i
        return u, self.head(u)         # (u_i, e_i)


class ExpertSet(nn.Module):
    """Empat expert, urutan MODALITIES."""

    def __init__(self, d: int, d_a: int = 256, n: int = M):
        super().__init__()
        self.d, self.d_a = d, d_a
        self.experts = nn.ModuleList(Expert(d, d_a) for _ in range(n))

    def forward(self, h):              # h: (B, 4, d)
        outs = [e(h[:, i]) for i, e in enumerate(self.experts)]
        u = torch.stack([o[0] for o in outs], dim=1)     # (B, 4, d_a)
        e = torch.stack([o[1] for o in outs], dim=1)     # (B, 4, 2)
        return u, e

    def __getitem__(self, i) -> Expert:
        return self.experts[i]

    def freeze(self) -> "ExpertSet":
        for p in self.parameters():
            p.requires_grad_(False)
        return self.eval()
