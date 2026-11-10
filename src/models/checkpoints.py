"""Simpan / muat checkpoint Tahap 2 dan Tahap 3 per outer fold dan run (cv0..cv4, final).
Tidak membaca feature cache."""
import torch

from src import paths
from src.common import load_json
from src.config import CFG, MAIN_BACKBONE, backbone_dim
from src.models.expert import ExpertSet
from src.models.methods import PROPOSED_CONFIGS, build_method


def _load(path, device):
    return torch.load(path, map_location=device, weights_only=False)


def save_experts(experts: ExpertSet, backbone: str, outer: int, run: str, meta: dict) -> None:
    path = paths.stage2_ckpt(backbone, outer, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": experts.state_dict(), "d": experts.d, "d_a": experts.d_a, **meta}, path)


def load_experts(backbone: str, outer: int, run: str, device) -> ExpertSet:
    ckpt = _load(paths.stage2_ckpt(backbone, outer, run), device)
    experts = ExpertSet(ckpt["d"], ckpt["d_a"])
    experts.load_state_dict(ckpt["state_dict"])
    return experts.to(device).freeze()


def save_method(method, name: str, backbone: str, outer: int, run: str, hp: dict, meta: dict) -> None:
    path = paths.stage3_ckpt(backbone, outer, name, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"name": name, "hp": hp, "state_dict": method.state_dict(), **meta}, path)


def load_stage3_meta(backbone: str, outer: int, name: str, run: str) -> dict:
    return _load(paths.stage3_ckpt(backbone, outer, name, run), "cpu")


def selected_config(backbone: str, outer: int) -> str:
    """Konfigurasi anti-collapse terpilih lewat inner CV outer fold ini (§11.5)."""
    return load_json(paths.selection_json(backbone, outer))["selected"]


def selected_backbone() -> str:
    """Backbone utama (frozen DINOv2; tidak ada pemilihan backbone pada rancangan nested CV)."""
    return MAIN_BACKBONE


def resolve_name(backbone: str, outer: int, name: str) -> str:
    return selected_config(backbone, outer) if name == "proposed" else name


def load_method(backbone: str, name: str, outer: int, run: str, device):
    """name boleh 'proposed' (diterjemahkan ke konfigurasi terpilih outer fold itu). Kembalian (method, ckpt)."""
    name = resolve_name(backbone, outer, name)
    if name == "single_modality":
        experts = load_experts(backbone, outer, run, device)
        return build_method(name, experts).to(device).eval(), {"name": name, "hp": {}}
    ckpt = _load(paths.stage3_ckpt(backbone, outer, name, run), device)
    experts = ExpertSet(backbone_dim(backbone), CFG["model"]["d_a"])
    method = build_method(name, experts, ckpt["hp"])
    method.load_state_dict(ckpt["state_dict"])
    return method.to(device).eval(), ckpt


__all__ = ["save_experts", "load_experts", "save_method", "load_method", "load_stage3_meta", "selected_config",
           "selected_backbone", "resolve_name", "PROPOSED_CONFIGS"]
