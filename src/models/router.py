"""§6.3 Router GateCNN (versi 2): membaca citra beberapa anchor + c, bukan feature backbone.

Input router = R anchor (default 6) yang tersebar merata di jendela anchor, channel tengah tiap triplet,
di-downsample 2x (224 -> 112): tensor (B, 4, R, 112, 112). Versi 1 hanya membaca slice pusat, padahal slice
pusat berisi lesi pada ±82% pasien dan core pada ±64% (technical.md §3.1, §6.3).
Pooling rata-rata + maksimum supaya variasi antarpasien tidak teredam oleh GroupNorm.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CFG, M

RCFG = CFG["model"]["router"]


def router_anchor_index(K: int, R: int = RCFG["n_anchors"]) -> torch.Tensor:
    return torch.linspace(0, K - 1, R).round().long()


def router_input(x: torch.Tensor, R: int = RCFG["n_anchors"], factor: int = RCFG["downsample"]) -> torch.Tensor:
    """x (B, 4, K, 3, H, W) -> (B, 4, R, H/factor, W/factor). Dipakai untuk cache dan end-to-end (sama persis)."""
    idx = router_anchor_index(x.shape[2], R).to(x.device)
    sel = x.index_select(2, idx)[:, :, :, 1].float()            # channel tengah triplet (slice k)
    B, m, r, H, W = sel.shape
    out = F.avg_pool2d(sel.reshape(B * m * r, 1, H, W), factor)
    return out.reshape(B, m, r, H // factor, W // factor)


class GateCNN(nn.Module):
    def __init__(self, p_gate: float = 0.3, channels=tuple(RCFG["channels"]), groups: int = RCFG["groups"],
                 hidden: int = RCFG["hidden"], n_mod: int = M, n_anchors: int = RCFG["n_anchors"]):
        super().__init__()
        self.n_anchors = n_anchors
        layers, cin = [], n_mod * n_anchors
        for ch in channels:                      # 112 -> 56 -> 28 -> 14 -> 7
            layers += [nn.Conv2d(cin, ch, 3, stride=2, padding=1), nn.GroupNorm(groups, ch), nn.GELU()]
            cin = ch
        self.features = nn.Sequential(*layers)
        self.mlp = nn.Sequential(nn.Linear(2 * cin + n_mod, hidden), nn.GELU(), nn.Dropout(p_gate),
                                 nn.Linear(hidden, n_mod))

    def forward(self, rimg: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """rimg (B, 4, R, h, w), c (B, 4) -> skor s (B, 4) sebelum masking."""
        B = rimg.shape[0]
        x = rimg.float() * c.float()[:, :, None, None, None]    # modalitas tidak tersedia = 0
        x = x.reshape(B, -1, *x.shape[-2:])
        f = self.features(x)
        z = torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=-1)
        return self.mlp(torch.cat([z.float(), c.float()], dim=-1))
