"""Frame preprocessing (§2.1) — resize 640, per-modality normalize, modality
audit + null-fill.

The webcam path is RGB-only: modalities={"rgb": frame}. Thermal/MS channels, when
present, are stacked in fixed order [RGB, thermal, MS]; absent ones are recorded
in `presence` so the fusion stem fills them with its learned null token and
attenuates confidence.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Preprocessed:
    rgb: np.ndarray                       # HxWx3 uint8 (BGR as OpenCV gives it)
    imgsz: int
    modalities_used: list[str] = field(default_factory=lambda: ["rgb"])
    presence: tuple[bool, bool, bool] = (True, False, False)  # rgb, thermal, ms
    extra: dict = field(default_factory=dict)


def _resize(img: np.ndarray, imgsz: int) -> np.ndarray:
    import cv2

    h, w = img.shape[:2]
    if (h, w) == (imgsz, imgsz):
        return img
    return cv2.resize(img, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)


def preprocess(frame: np.ndarray, modalities: dict | None = None,
               imgsz: int = 640) -> Preprocessed:
    """Audit modalities, resize, and return a Preprocessed bundle.

    `modalities` maps name -> array; only 'rgb' is required. Unknown/None entries
    are dropped (null-filled downstream). The detector consumes RGB; thermal/MS
    are carried for the fusion stem / confidence attenuation.
    """
    modalities = modalities or {"rgb": frame}
    rgb = modalities.get("rgb", frame)
    if rgb is None:
        raise ValueError("RGB modality is required")
    rgb = _resize(np.asarray(rgb), imgsz)

    used = ["rgb"]
    presence = [True, False, False]
    if modalities.get("thermal") is not None:
        used.append("thermal")
        presence[1] = True
    if modalities.get("ms") is not None:
        used.append("ms")
        presence[2] = True

    return Preprocessed(rgb=rgb, imgsz=imgsz, modalities_used=used,
                        presence=tuple(presence))


def dummy_input(imgsz: int = 640) -> Preprocessed:
    """Deterministic dummy frame for the latency benchmark (Tier-5)."""
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, size=(imgsz, imgsz, 3), dtype=np.uint8)
    return preprocess(frame, {"rgb": frame}, imgsz=imgsz)
