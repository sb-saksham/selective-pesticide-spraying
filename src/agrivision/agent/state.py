"""Agent state + typed I/O (§2.1, §3).

ModelOutput is what the perception stack hands the agent each frame. Decision is
what the agent emits. Live decisions are 'candidate' (debounced per GPS cell);
actuation happens per-pass on the VRA map, never per-frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..models.heads.det import Detection


@dataclass
class ModelOutput:
    detections: list[Detection]
    img_w: int
    img_h: int
    stress: object | None = None          # StressResult | None
    seg: object | None = None             # SegResult | None
    modalities_used: list[str] = field(default_factory=lambda: ["rgb"])
    confidence_scale: float = 1.0         # from FusionStem (missing modality -> <1)
    gps_cell: tuple[int, int] | None = None


@dataclass
class Decision:
    spray: bool                            # DEFAULT-SAFE: must be explicitly set True
    reason: str
    cls: int | None = None
    dose_ml_per_m2: float = 0.0
    confidence: float = 0.0
    candidate: bool = True                 # live = candidate; per-pass actuation flips this
    flagged_for_review: bool = False
    route: str = "none"                    # pesticide | fertilizer | irrigation | flag | none
    modalities_used: list[str] = field(default_factory=lambda: ["rgb"])
    severity: float = 0.0

    @staticmethod
    def no_spray(reason: str, **kw) -> Decision:
        kw.pop("spray", None)
        return Decision(spray=False, reason=reason, **kw)
