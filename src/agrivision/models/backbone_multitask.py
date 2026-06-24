"""Shared-backbone multitask model (§2.1).

In the realtime graph one shared backbone (YOLO-class, TRT FP16) feeds a
detection head (always on), a stress head (every N frames), and a toggleable
segmentation head. Exactly ONE model is resident in VRAM; the stress/anomaly head
is trained in a SEPARATE stage (§2.3).

Two things live here:
  - `build_detector(cfg)`: constructs the production Ultralytics YOLO detector for
    the 10 problem classes. Real weights come from training; this never fabricates
    accuracy.
  - `ReferenceMultiTaskNet`: a small torch module wiring FusionStem -> tiny shared
    trunk -> (det-proxy, stress-proxy) used by Tier-0 unit tests to verify shapes,
    modality dropout, and that one weight set handles any modality subset. It is
    NOT the production detector.
"""
from __future__ import annotations

from .fusion_stem import FusionStem, ModalitySpec

try:
    import torch
    import torch.nn as nn

    _TORCH = True
except Exception:  # pragma: no cover
    _TORCH = False
    nn = object  # type: ignore


def build_detector(cfg: dict):
    """Construct the production Ultralytics YOLO detector.

    Uses the configured arch/size/weights. Returns the Ultralytics `YOLO` object.
    Raises a clear error if Ultralytics isn't installed (preflight catches this).
    """
    from ultralytics import YOLO

    mcfg = cfg.get("model", {})
    weights = mcfg.get("detector", {}).get("weights", "yolov8s.pt")
    return YOLO(weights)


if _TORCH:

    class ReferenceMultiTaskNet(nn.Module):
        """FusionStem -> shared trunk -> {detection-proxy, stress-proxy}.

        Reference/test scaffold proving the multimodal contract; not production.
        """

        def __init__(self, spec: ModalitySpec | None = None, num_classes: int = 10,
                     width: int = 32, modality_dropout: float = 0.5):
            super().__init__()
            spec = spec or ModalitySpec()
            self.stem = FusionStem(spec, out_ch=width, modality_dropout=modality_dropout)
            self.trunk = nn.Sequential(
                nn.Conv2d(width, width, 3, stride=2, padding=1), nn.SiLU(),
                nn.Conv2d(width, width * 2, 3, stride=2, padding=1), nn.SiLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.det_head = nn.Linear(width * 2, num_classes)   # class logits (proxy)
            self.stress_head = nn.Linear(width * 2, 1)          # StressScore logit

        def forward(self, x, presence=None):
            feat, conf_scale = self.stem(x, presence)
            z = self.trunk(feat).flatten(1)
            det_logits = self.det_head(z)
            stress = torch.sigmoid(self.stress_head(z)).squeeze(-1)
            # confidence attenuation from missing modalities folds into stress conf
            return {"det_logits": det_logits, "stress": stress,
                    "confidence_scale": conf_scale.squeeze(-1)}

else:  # pragma: no cover

    class ReferenceMultiTaskNet:
        def __init__(self, *a, **k):
            raise RuntimeError("torch required for ReferenceMultiTaskNet")
