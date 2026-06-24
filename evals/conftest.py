"""Shared eval fixtures + helpers for the Tier-* gates."""
from __future__ import annotations

from pathlib import Path

import pytest

from agrivision.agent.state import ModelOutput
from agrivision.models.heads.det import Detection


@pytest.fixture(scope="session")
def cfg():
    from agrivision.utils.config import load_config

    root = Path(__file__).resolve().parents[1]
    return load_config(root / "configs" / "smoke.yaml")


def make_detection(cls: int, conf: float, size: float = 0.2, imgsz: int = 640) -> Detection:
    from agrivision.models.heads.det import _severity

    w = size * imgsz
    x1, y1 = imgsz / 2 - w / 2, imgsz / 2 - w / 2
    x2, y2 = x1 + w, y1 + w
    af = (w * w) / (imgsz * imgsz)
    return Detection(cls, conf, x1, y1, x2, y2, _severity(af, conf))


def healthy_output(imgsz: int = 640, modalities=None) -> ModelOutput:
    return ModelOutput(detections=[], img_w=imgsz, img_h=imgsz,
                       modalities_used=modalities or ["rgb"], confidence_scale=1.0)


def infested_output(cls: int = 1, conf: float = 0.9, imgsz: int = 640,
                    modalities=None, gps_cell=None) -> ModelOutput:
    return ModelOutput(detections=[make_detection(cls, conf, imgsz=imgsz)],
                       img_w=imgsz, img_h=imgsz,
                       modalities_used=modalities or ["rgb"], confidence_scale=1.0,
                       gps_cell=gps_cell)
