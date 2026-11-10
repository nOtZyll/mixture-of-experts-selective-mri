"""§7.2 Inference dari citra ke prediksi; dipakai pengukuran biaya (§14).

Mulai dari citra 2.5D hasil preprocessing di RAM (CPU). TIDAK memakai feature cache: backbone benar-benar
dijalankan, dan untuk modalitas yang tidak masuk S seluruh jalurnya dilewati (pemindahan seluruh anchor ke GPU,
backbone, adapter, expert head). Router dan aturan keputusan selalu dijalankan dan biayanya ikut terhitung.

backbones: satu modul (frozen, dipakai bersama) atau daftar 4 modul, satu per modalitas (LoRA yang sudah
digabung ke salinan bobot dasar).
"""
import torch

from src.common import autocast
from src.config import M, T1C
from src.inference.decision_rules import select
from src.models.expert import aggregate_slices
from src.models.fusion import fuse
from src.models.methods import ConcatFusion, PostExpertGating, Proposed, SingleModality, StaticWeightGating
from src.models.router import router_anchor_index, router_input


class EndToEnd:
    def __init__(self, backbones, method, rule=None, value=None, device="cuda"):
        self.backbones = list(backbones) if isinstance(backbones, (list, tuple)) else [backbones] * M
        assert len(self.backbones) == M
        for b in self.backbones:
            b.eval()
        self.method = method.eval()
        self.rule, self.value = rule, value
        self.device = torch.device(device)

    def _router_image(self, x):
        """Pindahkan HANYA anchor yang dibaca router (channel tengah) ke GPU lalu bentuk input router (§6.3)."""
        idx = router_anchor_index(x.shape[2])
        sel = x[:, :, idx, 1:2].to(self.device, non_blocking=True)          # (B, 4, R, 1, H, W)
        return router_input(sel.expand(-1, -1, -1, 3, -1, -1), R=len(idx))

    @torch.no_grad()
    def route(self, x, c):
        """Router saja: anchor router (CPU) -> GPU -> w. Untuk mengukur overhead router."""
        with autocast(self.device):
            return self.method.route(self._router_image(x), c.to(self.device))

    @torch.no_grad()
    def __call__(self, x, center, c):
        """x (B, 4, K, 3, H, W), center (tidak dipakai; kompatibilitas), c (B, 4) -- seluruhnya tensor CPU.

        Kembalian (prob (B, 2) CPU, S (B, 4) CPU bool).
        """
        dev = self.device
        B = x.shape[0]
        c_dev = c.to(dev)
        m = self.method
        with autocast(dev):
            w = None
            if isinstance(m, Proposed):
                w = m.route(self._router_image(x), c_dev)                      # sebelum expert mana pun
                S = c_dev.bool() if self.rule is None else select(self.rule, w, c_dev, self.value)
            elif isinstance(m, SingleModality):
                S = torch.zeros_like(c_dev, dtype=torch.bool)
                S[:, T1C] = c_dev[:, T1C].bool()
            else:
                S = c_dev.bool()
            S_cpu = S.cpu()                                                     # perlu untuk memilih jalur

            u = torch.zeros(B, M, m.experts.d_a, device=dev)
            e_t1c = None
            for i in range(M):
                rows = S_cpu[:, i].nonzero().squeeze(1)
                if rows.numel() == 0:
                    continue                                                    # expert i dilewati seluruhnya
                xi = x[rows, i].to(dev, non_blocking=True)                      # (n, K, 3, H, W)
                n, k = xi.shape[:2]
                f = self.backbones[i](xi.reshape(n * k, *xi.shape[2:]).float()).reshape(n, k, -1)
                u_i, e_i = m.experts[i](aggregate_slices(f))
                u[rows.to(dev), i] = u_i.float()
                if i == T1C:
                    e_t1c = torch.full((B, 2), float("nan"), device=dev)
                    e_t1c[rows.to(dev)] = e_i.float()

            if isinstance(m, Proposed):
                logits = fuse(w, u, S, m.head)
            elif isinstance(m, (PostExpertGating, StaticWeightGating, ConcatFusion)):
                logits, _ = m.combine(u, c_dev)
            elif isinstance(m, SingleModality):
                logits = e_t1c if e_t1c is not None else torch.full((B, 2), float("nan"), device=dev)
            else:
                raise TypeError(type(m))
            prob = torch.softmax(logits.float(), -1)
        return prob.cpu(), S_cpu
