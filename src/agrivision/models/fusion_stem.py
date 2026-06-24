"""Early-fusion stem (§2.2) — multimodality without big encoders.

Extra modalities enter as extra INPUT CHANNELS through a learned 1x1 fusion stem,
not separate networks. An absent modality -> learned null channel + confidence
attenuation. Modality dropout in training makes one weight set robust to ANY
subset, including laptop-webcam RGB-only.

Channel order is fixed: [RGB(3), thermal(1), MS(k)]. A presence vector marks which
modalities are real this frame; missing ones are filled with a learned null token
and reduce the emitted `confidence_scale`.
"""
from __future__ import annotations

from dataclasses import dataclass

try:
    import torch
    import torch.nn as nn

    _TORCH = True
except Exception:  # pragma: no cover - torch always present in real env
    _TORCH = False
    nn = object  # type: ignore


@dataclass
class ModalitySpec:
    rgb: int = 3
    thermal: int = 1
    ms_bands: int = 6

    @property
    def total_in(self) -> int:
        return self.rgb + self.thermal + self.ms_bands

    @property
    def names(self) -> list[str]:
        return ["rgb"] * self.rgb + ["thermal"] * self.thermal + ["ms"] * self.ms_bands


if _TORCH:

    class FusionStem(nn.Module):
        """[RGB(+thermal)(+MS)] -> learned 1x1 conv -> backbone width.

        Forward returns (fused_feature, confidence_scale) where confidence_scale
        in (0,1] attenuates downstream confidence when modalities are missing.
        """

        def __init__(self, spec: ModalitySpec | None = None, out_ch: int = 3,
                     modality_dropout: float = 0.5):
            super().__init__()
            self.spec = spec or ModalitySpec()
            self.modality_dropout = float(modality_dropout)
            self.out_ch = out_ch
            # learned null token per input channel (used when a modality is absent)
            self.null = nn.Parameter(torch.zeros(self.spec.total_in, 1, 1))
            # 1x1 fusion to backbone input width
            self.fuse = nn.Conv2d(self.spec.total_in, out_ch, kernel_size=1, bias=True)
            self.bn = nn.BatchNorm2d(out_ch)
            self.act = nn.SiLU()
            # base attenuation weights per modality group (rgb / thermal / ms)
            self.register_buffer("_group_sizes",
                                 torch.tensor([self.spec.rgb, self.spec.thermal,
                                               self.spec.ms_bands], dtype=torch.float32))

        def _apply_presence(self, x: torch.Tensor, presence: torch.Tensor) -> torch.Tensor:
            """Fill absent channels with the learned null token.

            x: (B, C, H, W); presence: (B, 3) bool/float for [rgb, thermal, ms].
            """
            b, c, h, w = x.shape
            rgb_n, th_n, ms_n = self.spec.rgb, self.spec.thermal, self.spec.ms_bands
            chan_pres = torch.cat([
                presence[:, 0:1].expand(b, rgb_n),
                presence[:, 1:2].expand(b, th_n),
                presence[:, 2:3].expand(b, ms_n),
            ], dim=1).to(x.dtype)  # (B, C)
            chan_pres = chan_pres.view(b, c, 1, 1)
            null = self.null.view(1, c, 1, 1).expand(b, c, h, w)
            return x * chan_pres + null * (1.0 - chan_pres)

        def _train_modality_dropout(self, presence: torch.Tensor) -> torch.Tensor:
            if not self.training or self.modality_dropout <= 0:
                return presence
            # never drop RGB (always available); randomly drop thermal/MS
            drop = (torch.rand_like(presence) < self.modality_dropout)
            drop[:, 0] = False
            return presence * (~drop).to(presence.dtype)

        def confidence_scale(self, presence: torch.Tensor) -> torch.Tensor:
            """Fraction of modality groups present, weighted by channel count.

            All modalities -> 1.0; RGB-only -> < 1.0 (attenuates confidence, §3).
            """
            w = self._group_sizes / self._group_sizes.sum()
            return (presence.to(w.dtype) * w).sum(dim=1, keepdim=True).clamp(0.05, 1.0)

        def forward(self, x: torch.Tensor, presence: torch.Tensor | None = None):
            if presence is None:
                presence = torch.ones(x.shape[0], 3, device=x.device, dtype=x.dtype)
            presence = self._train_modality_dropout(presence)
            x = self._apply_presence(x, presence)
            feat = self.act(self.bn(self.fuse(x)))
            return feat, self.confidence_scale(presence)

else:  # pragma: no cover

    class FusionStem:  # minimal stub so imports don't crash without torch
        def __init__(self, *a, **k):
            raise RuntimeError("torch is required for FusionStem")
