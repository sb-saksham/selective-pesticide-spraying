"""SprayAgent (§2.1, §3, §13) — the decision graph.

DEFAULT-SAFE: every path returns no-spray unless ALL interlocks pass. Two-sided
safety: a healthy image must yield ZERO spray triggers (gated by Tier-6 FPR), and
genuine infestations must not be silently missed (gated by Tier-6 FNR).

decide()       : per-image decision (used by eval / Tier-6).
decide_live()  : per-frame, debounced per GPS cell, labelled 'candidate'. Actuation
                 is per-pass on the VRA map, never per-frame.
"""
from __future__ import annotations

from . import safety_interlocks as interlocks
from .compliance import ComplianceLog
from .debounce import GPSCellDebouncer
from .dose_calculator import dose_for
from .state import Decision, ModelOutput


class SprayAgent:
    def __init__(self, cfg: dict, compliance_log: ComplianceLog | None = None):
        self.cfg = cfg
        live = cfg.get("live", {})
        self.debouncer = GPSCellDebouncer(
            frames=live.get("debounce_frames", 3),
            cell_m=live.get("gps_cell_m", 2.0),
        )
        self.compliance = compliance_log
        self.tau = cfg.get("deploy", {}).get("confidence_tau", 0.5)

    # ---- core, frame-agnostic decision -------------------------------------
    def _top_problem(self, mo: ModelOutput):
        # The SPRAY decision is driven by the top PESTICIDE-class detection above
        # the presence floor. Non-pesticide classes (7/8/9) are routed separately
        # by the interlocks and must not suppress a co-present infestation's spray.
        floor = self.cfg.get("deploy", {}).get("presence_floor", 0.0)
        non_pest = set(self.cfg.get("data", {}).get("non_pesticide_classes", [7, 8, 9]))
        candidates = [d for d in mo.detections
                      if d.conf >= floor and d.cls not in non_pest]
        if not candidates:
            return None
        return max(candidates, key=lambda d: d.conf)

    def decide(self, model_output: ModelOutput, candidate: bool = False) -> Decision:
        mo = model_output
        top = self._top_problem(mo)
        verdict = interlocks.check_all(mo, self.cfg, top)

        if not verdict.allow_spray:
            dec = Decision.no_spray(
                reason=verdict.reason,
                cls=(top.cls if top else None),
                confidence=(top.conf * mo.confidence_scale if top else 0.0),
                candidate=candidate,
                flagged_for_review=verdict.flagged_for_review,
                route=verdict.route,
                modalities_used=list(mo.modalities_used),
                severity=(top.severity if top else 0.0),
            )
        else:
            eff_conf = top.conf * mo.confidence_scale
            dose = dose_for(top.cls, top.severity, eff_conf)
            if dose <= 0.0:
                dec = Decision.no_spray(
                    reason="below_min_effective_dose",
                    cls=top.cls, confidence=eff_conf, candidate=candidate,
                    route="pesticide", modalities_used=list(mo.modalities_used),
                    severity=top.severity)
            else:
                dec = Decision(
                    spray=True, reason="spray_authorized", cls=top.cls,
                    dose_ml_per_m2=dose, confidence=eff_conf, candidate=candidate,
                    route="pesticide", modalities_used=list(mo.modalities_used),
                    severity=top.severity)

        if self.compliance is not None:
            self.compliance.record(dec, mo)
        return dec

    # ---- live: debounced per GPS cell, candidate only ----------------------
    def decide_live(self, model_output: ModelOutput) -> Decision:
        base = self.decide(model_output, candidate=True)
        cell = model_output.gps_cell
        if cell is None:
            # no GPS -> cannot debounce spatially; remain candidate, do not actuate
            base.candidate = True
            return base
        debounced_spray = self.debouncer.update(cell, base.spray)
        base.spray = debounced_spray and base.spray
        base.candidate = True  # live is ALWAYS candidate; per-pass map actuates
        return base

    def vra_map(self):
        """Per-pass Variable-Rate-Application map for actuation."""
        return self.debouncer.vra_map()
