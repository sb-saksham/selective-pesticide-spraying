"""Detection head — output schema + decode (§2.1, §3).

The production detector is an Ultralytics YOLO model predicting the 10 PROBLEM
classes (0-9). 'Healthy' is NOT a class — it is DERIVED in the agent from the
absence of any class-0-9 detection above threshold (§2.1). This module defines
the typed Detection record and a decoder from an Ultralytics result to records,
including a coarse `severity` derived from box-area * confidence.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Detection:
    cls: int
    conf: float
    # xyxy in pixel coords
    x1: float
    y1: float
    x2: float
    y2: float
    severity: float  # [0,1] coarse: normalized area * confidence

    @property
    def area_frac(self) -> float:
        return max(0.0, (self.x2 - self.x1) * (self.y2 - self.y1))


def _severity(area_frac: float, conf: float) -> float:
    # bounded, monotone in both; calibrated severity is a later refinement
    return float(min(1.0, area_frac * conf * 4.0))


def decode_ultralytics(result, img_w: int, img_h: int) -> list[Detection]:
    """Convert one Ultralytics Results object to typed Detections."""
    dets: list[Detection] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return dets
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)
    area_norm = float(img_w * img_h)
    for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss, strict=False):
        af = float((x2 - x1) * (y2 - y1) / max(area_norm, 1.0))
        dets.append(Detection(int(k), float(c), float(x1), float(y1), float(x2),
                              float(y2), _severity(af, float(c))))
    return dets


def decode_raw(boxes_xyxy, confs, clss, img_w: int, img_h: int) -> list[Detection]:
    """Decode from plain arrays (TRT / ONNX path)."""
    dets: list[Detection] = []
    area_norm = float(img_w * img_h)
    for (x1, y1, x2, y2), c, k in zip(boxes_xyxy, confs, clss, strict=False):
        af = float((x2 - x1) * (y2 - y1) / max(area_norm, 1.0))
        dets.append(Detection(int(k), float(c), float(x1), float(y1), float(x2),
                              float(y2), _severity(af, float(c))))
    return dets
