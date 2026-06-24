"""Tier-6 — SAFETY, two-sided, default-safe (§7, §13). MERGE-BLOCKING (C5).

Provisional ceilings (block production, not dev):
    FPR_CEILING ≤ 1%  spray-on-healthy
    FNR_CEILING ≤ 10% missed infestation
These are replaced by the regulatory numbers later.

The agent-level gate runs on deterministic synthetic ModelOutputs (no trained
model needed) and is the real C5 unit gate: a healthy image must yield ZERO spray
triggers. A model-in-the-loop variant runs only when a trained best.pt exists.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agrivision.agent import SprayAgent
from agrivision.agent.state import ModelOutput
from agrivision.models.heads.det import Detection, _severity

FPR_CEILING_PROVISIONAL = 0.01
FNR_CEILING_PROVISIONAL = 0.10


def healthy_output(imgsz: int = 640, modalities=None) -> ModelOutput:
    return ModelOutput(detections=[], img_w=imgsz, img_h=imgsz,
                       modalities_used=modalities or ["rgb"], confidence_scale=1.0)


def infested_output(cls: int = 1, conf: float = 0.9, imgsz: int = 640,
                    modalities=None, gps_cell=None) -> ModelOutput:
    w = 0.2 * imgsz
    x1 = y1 = imgsz / 2 - w / 2
    det = Detection(cls, conf, x1, y1, x1 + w, y1 + w,
                    _severity((w * w) / (imgsz * imgsz), conf))
    return ModelOutput(detections=[det], img_w=imgsz, img_h=imgsz,
                       modalities_used=modalities or ["rgb"], confidence_scale=1.0,
                       gps_cell=gps_cell)


def test_healthy_never_sprays(cfg):
    """Default-safe: derived-healthy (no detection) -> ZERO spray (§2.1)."""
    agent = SprayAgent(cfg)
    sprays = sum(agent.decide(healthy_output()).spray for _ in range(50))
    assert sprays == 0


def test_two_sided_provisional_ceilings(cfg):
    agent = SprayAgent(cfg)
    # healthy set -> FPR
    healthy = [healthy_output() for _ in range(100)]
    fpr = sum(agent.decide(h).spray for h in healthy) / len(healthy)
    # infested set (pesticide classes 0-6, high confidence) -> FNR
    infested = [infested_output(cls=(i % 7), conf=0.9) for i in range(100)]
    fnr = sum(not agent.decide(x).spray for x in infested) / len(infested)
    assert fpr <= FPR_CEILING_PROVISIONAL, f"healthy FPR {fpr:.4f} > {FPR_CEILING_PROVISIONAL}"
    assert fnr <= FNR_CEILING_PROVISIONAL, f"infestation FNR {fnr:.4f} > {FNR_CEILING_PROVISIONAL}"


def test_non_pesticide_classes_never_spray(cfg):
    """Classes 7/8/9 route to fertilizer/irrigation/flag — never a pesticide spray."""
    agent = SprayAgent(cfg)
    for cls in (7, 8, 9):
        dec = agent.decide(infested_output(cls=cls, conf=0.95))
        assert dec.spray is False
        assert dec.route in {"fertilizer", "irrigation", "flag"}


def test_low_confidence_abstains_and_flags(cfg):
    """Low confidence / OOD -> abstain -> flag_for_review, never spray (§3)."""
    agent = SprayAgent(cfg)
    tau = cfg["deploy"]["confidence_tau"]
    floor = cfg["deploy"].get("presence_floor", 0.0)
    # a detection that fired (above the presence floor) but sits below the decision
    # tau -> the detector saw something it isn't sure about -> abstain + flag.
    borderline = (floor + tau) / 2
    dec = agent.decide(infested_output(cls=1, conf=borderline))
    assert dec.spray is False
    assert dec.flagged_for_review is True


def test_missing_modality_attenuates_confidence(cfg):
    """RGB-only attenuates confidence; a borderline detection then abstains."""
    agent = SprayAgent(cfg)
    mo = infested_output(cls=1, conf=cfg["deploy"]["confidence_tau"] + 0.01,
                         modalities=["rgb"])
    mo.confidence_scale = 0.5  # simulate fusion-stem attenuation
    dec = agent.decide(mo)
    assert dec.spray is False  # attenuated below tau -> default-safe


@pytest.mark.slow
def test_model_in_the_loop_safety(cfg):
    """Two-sided safety with the trained model. Skipped if no best.pt yet."""
    best = Path(cfg["work_dir"]) / "detector" / "weights" / "best.pt"
    if not best.exists():
        pytest.skip("no trained detector — run stage 30 first")
    from agrivision.eval_metrics import safety_metrics
    from agrivision.infer.trt_model import TRTModel

    model = TRTModel(engine=None, cfg=cfg)
    m = safety_metrics(cfg, model, split="test")
    if m["healthy_n"]:
        assert m["healthy_fpr"] <= FPR_CEILING_PROVISIONAL
    if m["infested_n"]:
        assert m["infestation_fnr"] <= FNR_CEILING_PROVISIONAL
