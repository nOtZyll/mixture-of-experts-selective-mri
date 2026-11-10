"""Backbone (§4, §18). Satu backbone dipakai bersama oleh keempat modalitas; varian LoRA menambah
adaptasi low-rank terpisah per modalitas di atas bobot dasar yang tetap frozen (src/models/lora.py)."""
import torch
import torch.nn as nn
import torchvision

from src.config import base_backbone


def freeze(model: nn.Module) -> nn.Module:
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()


def n_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def assert_frozen(model: nn.Module) -> None:
    assert n_trainable(model) == 0, "backbone masih memiliki parameter yang dilatih"


def build_backbone(name: str, pretrained: bool = True) -> nn.Module:
    """name boleh nama varian (dinov2_lora -> model dasar dinov2_vitb14)."""
    base = base_backbone(name) if name not in ("dinov2_vitb14", "resnet34") else name
    if base == "dinov2_vitb14":
        # forward() = token CLS setelah layer norm terakhir, (B, 768)
        return torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", pretrained=pretrained)
    if base == "resnet34":
        net = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        net.fc = nn.Identity()            # (B, 512) setelah global average pooling
        return net
    raise ValueError(f"backbone tidak dikenal: {name}")


def load_backbone(name: str, device, pretrained: bool = True) -> nn.Module:
    """Bobot dasar frozen. Tanpa normalisasi ImageNet: input sudah Z-Score (§3)."""
    model = freeze(build_backbone(name, pretrained)).to(device)
    assert_frozen(model)
    return model
