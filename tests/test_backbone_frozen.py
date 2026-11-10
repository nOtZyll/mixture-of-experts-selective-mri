import torch
import torch.nn as nn

from src.models.backbone import load_backbone, n_trainable
from src.models.lora import (LoRAQV, inject_lora, load_lora_state, lora_parameters, lora_state, merge_into_copy,
                             set_active)
from tests.helpers import make_method


def test_backbone_frozen():
    model = load_backbone("resnet34", "cpu", pretrained=False)
    assert n_trainable(model) == 0


def test_experts_frozen_in_stage3():
    for name in ("proposed_entropy", "post_expert_gating", "static_weight_gating", "concat_fusion"):
        m = make_method(name)
        assert all(not p.requires_grad for p in m.experts.parameters())
        group_ids = {id(p) for g in m.param_groups().values() for p in g}
        assert not group_ids & {id(p) for p in m.experts.parameters()}


class _Attn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d)

    def forward(self, x):
        return self.qkv(x)[..., : x.shape[-1]]


class _Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attn = _Attn(d)

    def forward(self, x):
        return x + self.attn(x) + self.attn.qkv(x)[..., -x.shape[-1]:]


class _TinyViT(nn.Module):
    """Struktur blocks[*].attn.qkv seperti DINOv2, cukup untuk menguji LoRA."""

    def __init__(self, d=12, n=3):
        super().__init__()
        self.blocks = nn.ModuleList(_Block(d) for _ in range(n))

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


def test_lora_base_frozen_and_identity_at_init():
    torch.manual_seed(0)
    base = _TinyViT()
    x = torch.randn(5, 12)
    ref = base(x)
    model = inject_lora(base, n_sets=4)
    set_active(model, 2)
    assert torch.allclose(model(x), ref, atol=1e-6)                  # B = 0 -> identik dengan backbone dasar
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    base_ids = {id(m.qkv.weight) for m in model.modules() if isinstance(m, LoRAQV)}
    assert not trainable & base_ids                                   # bobot dasar frozen
    assert {id(p) for p in lora_parameters(model, 2)} <= trainable


def test_lora_merge_equals_wrapped():
    torch.manual_seed(1)
    base = _TinyViT()
    model = inject_lora(_TinyViT(), n_sets=4)
    model.load_state_dict({k.replace(".qkv.weight", ".qkv.qkv.weight").replace(".qkv.bias", ".qkv.qkv.bias"): v
                           for k, v in base.state_dict().items()}, strict=False)
    with torch.no_grad():
        for p in lora_parameters(model, 1):
            p.normal_(0, 0.1)
    set_active(model, 1)
    x = torch.randn(7, 12)
    merged = merge_into_copy(base, lora_state(model, 1))
    assert torch.allclose(model(x), merged(x), atol=1e-5)
    load_lora_state(model, 3, lora_state(model, 1))                   # salin set 1 -> set 3
    set_active(model, 3)
    assert torch.allclose(model(x), merged(x), atol=1e-5)
