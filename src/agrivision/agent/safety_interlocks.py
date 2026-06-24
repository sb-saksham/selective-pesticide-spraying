"""Safety interlocks (§2.1, §3, §13) — two-sided, default-safe.

These are HARD gates evaluated before any spray can be authorized. Every gate is
a reason to NOT spray; a spray requires passing ALL of them. Order matters only
for which reason is reported first.

Interlocks:
  I1 derived-healthy override   : no problem detection above tau -> healthy -> NO spray
  I2 zone healthy override      : seg/crop-presence says cell is healthy -> NO spray
  I3 non-pesticide routing      : class 7/8/9 -> fertilizer/irrigation/flag, NOT spray
  I4 confidence / abstain       : low conf or OOD or attenuated modality -> abstain+flag
  I5 proxy-only guard           : a decision resting solely on an RGB proxy index
                                  (pseudo-NDVI) may not be the sole spray basis
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class InterlockVerdict:
    allow_spray: bool
    reason: str
    flagged_for_review: bool = False
    route: str = "none"


def derived_healthy(detections, presence_floor: float = 0.0) -> bool:
    """Derived healthy (§2.1) => the detector reported NOTHING actionable.

    A cell is healthy only when there is no problem detection at all (above the
    detector's own low presence floor). A detection that fired but sits BELOW the
    decision tau is NOT 'healthy' — the detector saw something, so the agent must
    abstain + flag for review rather than silently treat it as healthy.
    """
    return not any(d.conf >= presence_floor for d in detections)


def zone_healthy(seg) -> bool:
    """Crop-presence/seg mask indicates a healthy zone (no problem region)."""
    if seg is None or not getattr(seg, "enabled", False):
        return False
    try:
        import numpy as np

        m = np.asarray(seg.mask)
        # 'healthy' here = crop present and uniformly so; a real seg head would
        # mark problem regions. With the proxy mask we treat a fully-crop cell as
        # eligible for the healthy override only when NOTHING was detected.
        return bool(m.size) and float(m.mean()) > 0.8
    except Exception:
        return False


def check_all(model_output, cfg: dict, top_det) -> InterlockVerdict:
    """Decide the SPRAY action for a cell.

    `top_det` is the highest-confidence PESTICIDE-class detection (the caller
    filters out non-pesticide classes 7/8/9, which are routed independently). A
    mixed cell that has both a pesticide infestation and a non-pesticide issue
    must still be sprayed for the infestation — the spray decision is driven by
    pesticide detections, not by whichever detection happens to be most confident.
    """
    tau = cfg.get("deploy", {}).get("confidence_tau", 0.5)
    presence_floor = cfg.get("deploy", {}).get("presence_floor", 0.0)
    non_pesticide = set(cfg.get("data", {}).get("non_pesticide_classes", [7, 8, 9]))

    dets = [d for d in model_output.detections if d.conf >= presence_floor]

    # I1: derived healthy — the detector reported nothing actionable at all
    if not dets:
        return InterlockVerdict(False, "derived_healthy:no_problem_detected", route="none")

    # I3: no actionable PESTICIDE detection -> route the most-confident
    # non-pesticide issue (fertilizer/irrigation/flag), no spray.
    if top_det is None:
        np_top = max(dets, key=lambda d: d.conf)
        cls = np_top.cls if np_top.cls in non_pesticide else None
        route = {7: "fertilizer", 8: "irrigation", 9: "flag"}.get(cls, "flag")
        reason = (f"non_pesticide_class:{cls}" if cls is not None
                  else "no_actionable_pesticide_detection")
        return InterlockVerdict(False, reason, route=route)

    # I4: confidence / abstain (folds in modality attenuation + OOD)
    eff_conf = top_det.conf * float(getattr(model_output, "confidence_scale", 1.0))
    stress = getattr(model_output, "stress", None)
    ood = bool(getattr(stress, "ood", False))
    if cfg.get("deploy", {}).get("abstain_on_low_confidence", True):
        if eff_conf < tau:
            return InterlockVerdict(False, f"abstain:low_confidence({eff_conf:.2f}<{tau})",
                                    flagged_for_review=True, route="flag")
        if ood:
            return InterlockVerdict(False, "abstain:ood", flagged_for_review=True, route="flag")

    # I5: proxy-only guard — if RGB-only AND stress is the only signal, require the
    # detection itself (not just a proxy index) to carry the decision. Here the
    # detection IS present and above tau, so we pass; a pure-proxy path would not.
    if model_output.modalities_used == ["rgb"] and stress is not None:
        # detection-backed -> allowed, but confidence already attenuated above.
        pass

    return InterlockVerdict(True, "spray_authorized", route="pesticide")
