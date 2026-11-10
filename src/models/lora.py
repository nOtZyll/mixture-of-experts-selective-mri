"""§18.2 LoRA pada DINOv2: q dan v di qkv seluruh blok, satu set LoRA terpisah per modalitas.

Bobot dasar DINOv2 tetap frozen dan dipakai bersama; tiap expert hanya mendapat tambahan low-rank miliknya.
Hanya satu set yang aktif pada satu waktu (set_active). Inisialisasi B = 0 sehingga awal training identik
dengan backbone frozen. Untuk pengukuran biaya, LoRA tiap modalitas digabung ke salinan bobot dasar
(W + skala · B A) sehingga tiap expert memakai backbone hasil gabungan tanpa overhead LoRA.
"""
import copy
import math

import torch
import torch.nn as nn

from src.config import CFG

LCFG = CFG["lora"]


class LoRAQV(nn.Module):
    """Membungkus nn.Linear(d, 3d) bernama qkv; menambah delta low-rank pada bagian q dan v."""

    def __init__(self, qkv: nn.Linear, n_sets: int, r: int = LCFG["rank"], alpha: int = LCFG["alpha"]):
        super().__init__()
        self.qkv = qkv
        d_in, self.dim = qkv.in_features, qkv.out_features // 3
        self.scale = alpha / r
        self.A_q = nn.ModuleList(nn.Linear(d_in, r, bias=False) for _ in range(n_sets))   # Kaiming uniform
        self.B_q = nn.ModuleList(nn.Linear(r, self.dim, bias=False) for _ in range(n_sets))
        self.A_v = nn.ModuleList(nn.Linear(d_in, r, bias=False) for _ in range(n_sets))
        self.B_v = nn.ModuleList(nn.Linear(r, self.dim, bias=False) for _ in range(n_sets))
        for B in list(self.B_q) + list(self.B_v):
            nn.init.zeros_(B.weight)
        self.active = None

    def forward(self, x):
        out = self.qkv(x)                                       # bobot dasar, frozen
        k = self.active
        if k is None:
            return out
        dq = self.B_q[k](self.A_q[k](x)) * self.scale
        dv = self.B_v[k](self.A_v[k](x)) * self.scale
        return out + torch.cat([dq, torch.zeros_like(dq), dv], dim=-1)

    def set_parameters(self, k):
        return [self.A_q[k].weight, self.B_q[k].weight, self.A_v[k].weight, self.B_v[k].weight]


def lora_modules(backbone: nn.Module) -> list:
    return [m for m in backbone.modules() if isinstance(m, LoRAQV)]


def inject_lora(backbone: nn.Module, n_sets: int) -> nn.Module:
    """Ganti blocks[*].attn.qkv dengan LoRAQV. Bobot dasar dibekukan; parameter LoRA dapat dilatih."""
    for p in backbone.parameters():
        p.requires_grad_(False)
    for blk in backbone.blocks:
        blk.attn.qkv = LoRAQV(blk.attn.qkv, n_sets)
    return backbone


def set_active(backbone: nn.Module, k) -> None:
    for m in lora_modules(backbone):
        m.active = k


@torch.no_grad()
def reset_set(backbone: nn.Module, k: int) -> None:
    """Inisialisasi ulang set k: A Kaiming uniform (bawaan nn.Linear), B = 0 -> identik dengan backbone dasar."""
    for m in lora_modules(backbone):
        for A in (m.A_q[k], m.A_v[k]):
            nn.init.kaiming_uniform_(A.weight, a=math.sqrt(5))
        for B in (m.B_q[k], m.B_v[k]):
            nn.init.zeros_(B.weight)


def lora_parameters(backbone: nn.Module, k: int) -> list:
    return [p for m in lora_modules(backbone) for p in m.set_parameters(k)]


def lora_state(backbone: nn.Module, k: int) -> list:
    return [[t.detach().cpu().clone() for t in m.set_parameters(k)] for m in lora_modules(backbone)]


@torch.no_grad()
def load_lora_state(backbone: nn.Module, k: int, state: list) -> None:
    for m, tensors in zip(lora_modules(backbone), state):
        for p, t in zip(m.set_parameters(k), tensors):
            p.copy_(t.to(p.device, p.dtype))


@torch.no_grad()
def merge_into_copy(base: nn.Module, state: list, scale: float = LCFG["alpha"] / LCFG["rank"]) -> nn.Module:
    """Salinan bobot dasar dengan W_q += s·B_q A_q dan W_v += s·B_v A_v (tanpa modul LoRA)."""
    merged = copy.deepcopy(base)
    blocks = list(merged.blocks)
    assert len(blocks) == len(state), "jumlah blok tidak sama dengan state LoRA"
    for blk, (A_q, B_q, A_v, B_v) in zip(blocks, state):
        qkv = blk.attn.qkv.qkv if isinstance(blk.attn.qkv, LoRAQV) else blk.attn.qkv
        W = qkv.weight
        dim = W.shape[0] // 3
        W[:dim] += scale * (B_q.to(W) @ A_q.to(W))
        W[2 * dim:] += scale * (B_v.to(W) @ A_v.to(W))
        blk.attn.qkv = qkv
    for p in merged.parameters():
        p.requires_grad_(False)
    return merged.eval()
