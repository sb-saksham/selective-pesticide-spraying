"""Stage 50 — eval & gates (§7).

Runs Tier-1 (detection metrics, incl. a cross-dataset note), Tier-2 smoke
('not proof'), and Tier-6 two-sided safety with PROVISIONAL ceilings (blocks
production, not dev). Writes runs/eval_report.json with provenance. Tier-6 is
merge-blocking: a ceiling breach fails the stage.
"""
from __future__ import annotations

from pathlib import Path

from ..eval_metrics import detection_val, safety_metrics, write_report
from ..infer.trt_model import TRTModel
from ..utils.logging import get_logger
from ._base import stage_cli

log = get_logger("stage.eval")


def main(cfg: dict) -> None:
    safety = cfg.get("safety", {})
    fpr_ceiling = safety.get("fpr_ceiling", 0.01)
    fnr_ceiling = safety.get("fnr_ceiling", 0.10)

    # Use the trained PyTorch model (pre-export) for eval; TRT delta is Tier-5/70.
    model = TRTModel(engine=None, cfg=cfg)

    tier1 = detection_val(cfg)
    log.info("Tier-1 detection: %s", tier1)

    tier6 = safety_metrics(cfg, model, split="test")
    log.info("Tier-6 safety: FPR=%.4f (ceil %.4f) FNR=%.4f (ceil %.4f)",
             tier6["healthy_fpr"], fpr_ceiling, tier6["infestation_fnr"], fnr_ceiling)

    report = {
        "tier1_detection": tier1,
        "tier2_smoke": {"note": "synthetic visual smoke — NOT proof of accuracy"},
        "tier6_safety": {
            **tier6,
            "fpr_ceiling_provisional": fpr_ceiling,
            "fnr_ceiling_provisional": fnr_ceiling,
            "fpr_pass": tier6["healthy_fpr"] <= fpr_ceiling,
            "fnr_pass": tier6["infestation_fnr"] <= fnr_ceiling,
        },
        "cross_dataset_note": (
            "Cross-dataset eval (train one source, test another) is MANDATORY for "
            "real data (§4.4). With synthetic-smoke data there is a single source, "
            "so this run cannot satisfy the cross-dataset requirement — flagged."),
    }
    out = write_report(cfg, report, Path(cfg.get("work_dir", "./runs")) / "eval_report.json")
    log.info("wrote %s", out)

    # merge-blocking Tier-6 gate
    if tier6["healthy_n"] == 0:
        raise SystemExit("Tier-6: no healthy samples in test split — cannot gate FPR.")
    if tier6["healthy_fpr"] > fpr_ceiling:
        raise SystemExit(
            f"Tier-6 FAIL: healthy FPR {tier6['healthy_fpr']:.4f} > {fpr_ceiling}")
    if tier6["infested_n"] > 0 and tier6["infestation_fnr"] > fnr_ceiling:
        raise SystemExit(
            f"Tier-6 FAIL: infestation FNR {tier6['infestation_fnr']:.4f} > {fnr_ceiling}")
    log.info("Tier-6 PASS (provisional ceilings).")


if __name__ == "__main__":
    stage_cli(main)
