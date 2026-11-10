"""§7-8 Metode yang diusulkan dan metode pembanding, dengan antarmuka yang sama.

forward_train(h, center, c) -> (logits (B, 2), w (B, 4) atau None)
predict(h, center, c, rule=None, value=None) -> {"prob": (B, 2), "w": (B, 4) atau None, "S": (B, 4) bool}

Aturan keputusan hanya dipakai di predict (inference) dan HANYA oleh metode yang diusulkan.
Modul decision_rules diimpor di dalam predict supaya kode training tidak pernah memuatnya.
"""
import torch
import torch.nn as nn

from src.config import CFG, M, T1C
from src.models.expert import ExpertSet
from src.models.fusion import fuse, masked_softmax
from src.models.router import GateCNN

PROPOSED_CONFIGS = ("proposed_entropy", "proposed_curriculum")
TUNED_METHODS = ("post_expert_gating",) + PROPOSED_CONFIGS
UNTUNED_METHODS = ("concat_fusion", "static_weight_gating")
STAGE3_METHODS = TUNED_METHODS + UNTUNED_METHODS
COMPARATORS = ("concat_fusion", "post_expert_gating", "static_weight_gating", "single_modality")


class BaseMethod(nn.Module):
    """Expert Tahap 2 selalu frozen di Tahap 3."""

    def __init__(self, experts: ExpertSet):
        super().__init__()
        self.experts = experts.freeze()

    def expert_features(self, h, c):
        """u (B, 4, d_a); feature modalitas yang tidak tersedia diisi 0."""
        with torch.no_grad():
            u, _ = self.experts(h)
        return u * c.to(u.dtype).unsqueeze(-1)

    def param_groups(self) -> dict:
        return {"router": [], "head": []}

    def train(self, mode: bool = True):
        super().train(mode)
        self.experts.eval()
        return self


class Proposed(BaseMethod):
    """Router GateCNN membaca citra sebelum expert mana pun dijalankan (§6.3, §7)."""

    uses_router = True

    def __init__(self, experts, d_a, p_gate, temperature=1.0):
        super().__init__(experts)
        self.router = GateCNN(p_gate)
        self.head = nn.Linear(d_a, 2)
        self.T = temperature

    def route(self, center, c):
        return masked_softmax(self.router(center, c), c, self.T)

    def combine(self, u, w, S):
        return fuse(w, u, S, self.head)

    def forward_train(self, h, center, c):
        w = self.route(center, c)
        u = self.expert_features(h, c)
        return self.combine(u, w, c.bool()), w          # saat training seluruh expert tersedia dijalankan

    @torch.no_grad()
    def predict(self, h, center, c, rule=None, value=None):
        w = self.route(center, c)
        if rule is None:
            S = c.bool()
        else:
            from src.inference.decision_rules import select
            S = select(rule, w, c, value)
        u = self.expert_features(h, c)
        return {"prob": torch.softmax(self.combine(u, w, S).float(), -1), "w": w, "S": S}

    def param_groups(self):
        return {"router": list(self.router.parameters()), "head": list(self.head.parameters())}


class PostExpertGating(BaseMethod):
    """Gate dihitung dari feature expert + c, setelah seluruh expert tersedia dijalankan."""

    uses_router = False

    def __init__(self, experts, d_a, p_gate, temperature=1.0, hidden=CFG["model"]["router"]["hidden"]):
        super().__init__(experts)
        self.gate = nn.Sequential(nn.Linear(M * d_a + M, hidden), nn.GELU(), nn.Dropout(p_gate),
                                  nn.Linear(hidden, M))
        self.head = nn.Linear(d_a, 2)
        self.T = temperature

    def combine(self, u, c):
        z = torch.cat([u.flatten(1), c.to(u.dtype)], dim=-1)
        w = masked_softmax(self.gate(z), c, self.T)
        return fuse(w, u, c.bool(), self.head), w

    def forward_train(self, h, center, c):
        return self.combine(self.expert_features(h, c), c)

    @torch.no_grad()
    def predict(self, h, center, c, rule=None, value=None):
        logits, w = self.combine(self.expert_features(h, c), c)
        return {"prob": torch.softmax(logits.float(), -1), "w": w, "S": c.bool()}

    def param_groups(self):
        return {"router": list(self.gate.parameters()), "head": list(self.head.parameters())}


class StaticWeightGating(BaseMethod):
    """Empat parameter bobot, sama untuk semua pasien."""

    uses_router = False

    def __init__(self, experts, d_a, temperature=1.0):
        super().__init__(experts)
        self.a = nn.Parameter(torch.zeros(M))
        self.head = nn.Linear(d_a, 2)
        self.T = temperature

    def combine(self, u, c):
        w = masked_softmax(self.a.expand(u.shape[0], M), c, self.T)
        return fuse(w, u, c.bool(), self.head), w

    def forward_train(self, h, center, c):
        return self.combine(self.expert_features(h, c), c)

    @torch.no_grad()
    def predict(self, h, center, c, rule=None, value=None):
        logits, w = self.combine(self.expert_features(h, c), c)
        return {"prob": torch.softmax(logits.float(), -1), "w": w, "S": c.bool()}

    def param_groups(self):
        return {"router": [self.a], "head": list(self.head.parameters())}


class ConcatFusion(BaseMethod):
    """Pers. 2.15: concat feature expert (0 jika hilang) -> Linear(4 d_a, 2)."""

    uses_router = False

    def __init__(self, experts, d_a):
        super().__init__(experts)
        self.head = nn.Linear(M * d_a, 2)

    def combine(self, u, c):
        return self.head((u * c.to(u.dtype).unsqueeze(-1)).flatten(1)), None

    def forward_train(self, h, center, c):
        return self.combine(self.expert_features(h, c), c)

    @torch.no_grad()
    def predict(self, h, center, c, rule=None, value=None):
        logits, _ = self.combine(self.expert_features(h, c), c)
        return {"prob": torch.softmax(logits.float(), -1), "w": None, "S": c.bool()}

    def param_groups(self):
        return {"router": [], "head": list(self.head.parameters())}


class SingleModality(BaseMethod):
    """Expert T1c Tahap 2 apa adanya; tanpa Tahap 3. Prob = NaN jika T1c tidak tersedia."""

    uses_router = False

    def forward_train(self, h, center, c):
        raise RuntimeError("Single-Modality Baseline tidak memiliki komponen Tahap 3")

    @staticmethod
    def prob_from_logits(e_t1c, c):
        prob = torch.softmax(e_t1c.float(), -1)
        prob[c[:, T1C] == 0] = float("nan")
        return prob

    @torch.no_grad()
    def predict(self, h, center, c, rule=None, value=None):
        _, e = self.experts[T1C](h[:, T1C])
        S = torch.zeros_like(c, dtype=torch.bool)
        S[:, T1C] = c[:, T1C].bool()
        return {"prob": self.prob_from_logits(e, c), "w": None, "S": S}


def build_method(name: str, experts: ExpertSet, hp: dict | None = None) -> BaseMethod:
    hp = hp or {}
    d_a = experts.d_a
    T = CFG["model"]["temperature"]
    if name in PROPOSED_CONFIGS:
        return Proposed(experts, d_a, hp.get("p_gate", 0.0), T)
    if name == "post_expert_gating":
        return PostExpertGating(experts, d_a, hp.get("p_gate", 0.0), T)
    if name == "static_weight_gating":
        return StaticWeightGating(experts, d_a, T)
    if name == "concat_fusion":
        return ConcatFusion(experts, d_a)
    if name == "single_modality":
        return SingleModality(experts)
    raise ValueError(f"metode tidak dikenal: {name}")
