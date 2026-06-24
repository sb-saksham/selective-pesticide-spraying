"""Compliance + audit logging (§13).

Every authorized spray decision is recorded with the evidence that justified it
(class, confidence, modalities, dose, provenance) so a pass can be audited. An
LLM, if ever added, is ADVISORY ONLY and has no actuator path — this module has
no write-to-actuator capability either; it only records.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path


class ComplianceLog:
    def __init__(self, path: str | Path = "runs/compliance_log.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, decision, model_output, extra: dict | None = None) -> None:
        rec = {
            "ts": time.time(),
            "spray": decision.spray,
            "route": decision.route,
            "cls": decision.cls,
            "dose_ml_per_m2": decision.dose_ml_per_m2,
            "confidence": decision.confidence,
            "reason": decision.reason,
            "flagged_for_review": decision.flagged_for_review,
            "modalities_used": decision.modalities_used,
            "gps_cell": getattr(model_output, "gps_cell", None),
        }
        if extra:
            rec.update(extra)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def decision_summary(decision) -> dict:
    return asdict(decision)
