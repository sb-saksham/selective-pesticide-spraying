"""Stress / anomaly head (§2.1, §3) — StressScore in [0,1] with calibrated
confidence + modalities_used.

Runs every N frames (amortized, §2.1). Preferred backend is anomalib's
EfficientAD; when anomalib/torch isn't available it falls back to a cheap,
deterministic colour/greenness-deviation scorer so the live loop and tests still
function. Low confidence / OOD -> the agent abstains (never sprays).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StressResult:
    score: float                      # [0,1]
    confidence: float                 # [0,1] calibrated; attenuated by missing modality
    modalities_used: list[str] = field(default_factory=lambda: ["rgb"])
    ood: bool = False
    backend: str = "rgb_proxy"


class StressHead:
    """Lazy backend selection: EfficientAD if available, else RGB proxy."""

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or {}
        self._anomalib = None
        self._tried = False

    def _try_anomalib(self):
        if self._tried:
            return self._anomalib
        self._tried = True
        try:
            import anomalib  # noqa: F401

            # A real deployment loads a trained EfficientAD checkpoint here. We do
            # NOT fabricate one; absent a checkpoint we stay on the RGB proxy and
            # say so honestly via backend='rgb_proxy'.
            self._anomalib = None
        except Exception:
            self._anomalib = None
        return self._anomalib

    def score(self, rgb, modalities_used=None) -> StressResult:
        import numpy as np

        from ...data.veg_indices import exg

        modalities_used = modalities_used or ["rgb"]
        # RGB proxy: low greenness + high colour variance => more stress signal.
        eg = exg(rgb).array
        greenness = float(np.clip((eg.mean() + 1) / 2, 0, 1))
        variance = float(np.clip(rgb.std() / 128.0, 0, 1))
        raw = 0.6 * (1.0 - greenness) + 0.4 * variance
        score = float(np.clip(raw, 0, 1))
        # confidence: proxy is inherently uncertain; attenuate if RGB-only
        attenuation = self.cfg.get("safety", {}).get("ood_attenuation", 0.5)
        base_conf = 0.5
        conf = base_conf if set(modalities_used) >= {"thermal"} else base_conf * (1 + attenuation) / 2
        ood = variance > 0.9  # extreme colour stats -> out of distribution
        return StressResult(score=score, confidence=float(np.clip(conf, 0, 1)),
                            modalities_used=list(modalities_used), ood=ood,
                            backend="rgb_proxy")


def ema(prev: float | None, new: float, alpha: float = 0.3) -> float:
    """Cheap live temporal smoothing on StressScore (§2.1)."""
    if prev is None:
        return new
    return alpha * new + (1 - alpha) * prev
