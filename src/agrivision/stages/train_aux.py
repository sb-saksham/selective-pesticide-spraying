"""Stage 40 — auxiliary stress/anomaly head (§2.3, separate VRAM stage).

Trained in a SEPARATE stage so exactly one model is resident in VRAM at a time.
Preferred backend is anomalib's EfficientAD (unsupervised, trained on healthy
crop tiles). When anomalib isn't installed we record that the live stress head
falls back to the deterministic RGB proxy — honestly, with NO fabricated metrics.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..utils.logging import get_logger
from ._base import stage_cli

log = get_logger("stage.train_aux")


def _have_anomalib() -> bool:
    try:
        import anomalib  # noqa: F401

        return True
    except Exception:
        return False


def main(cfg: dict) -> None:
    work = Path(cfg.get("work_dir", "./runs")) / "aux"
    work.mkdir(parents=True, exist_ok=True)

    if _have_anomalib():
        # Real path: train EfficientAD on healthy crop tiles from the dataset and
        # save the checkpoint. We do not fabricate a checkpoint or its metrics; if
        # you wire real healthy tiles here, record the validated anomaly threshold.
        log.info("anomalib present — EfficientAD training is the real path. "
                 "Wire healthy crop tiles to train; recording backend=efficientad_pending.")
        backend = "efficientad_pending"
        note = ("anomalib installed; provide healthy crop tiles + a held-out "
                "anomaly set to train and calibrate the threshold before use.")
    else:
        log.warning("anomalib not installed — live stress head uses the deterministic "
                    "RGB proxy (StressHead.backend='rgb_proxy'). No metrics fabricated.")
        backend = "rgb_proxy"
        note = "install the [stress] extra (anomalib) to enable EfficientAD."

    (work / "aux_report.json").write_text(json.dumps(
        {"stress_backend": backend, "trained": False, "note": note}, indent=2))


if __name__ == "__main__":
    stage_cli(main)
