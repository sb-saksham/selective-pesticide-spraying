"""Segmentation head (§2.1) — TOGGLEABLE (off to hold 30 FPS).

When the frame budget is tight the FPS-protection ladder turns segmentation off
(it becomes offline/on-demand). When on, it produces a crop-presence / region
mask used to (a) confirm a derived-healthy cell and (b) localize spray regions.

Production masks come from the YOLO-seg head or an offline SAM2 auto-label pass.
With no seg weights we fall back to a deterministic crop-presence mask from RGB
greenness so the toggle and downstream logic remain testable.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SegResult:
    mask: object      # HxW bool/float ndarray
    enabled: bool
    backend: str


class SegHead:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or {}
        heads = self.cfg.get("model", {}).get("heads", {})
        self.enabled = bool(heads.get("segmentation", False))

    def set_enabled(self, on: bool) -> None:
        """FPS-protection ladder toggles this (§2 changelog)."""
        self.enabled = on

    def infer(self, rgb) -> SegResult:
        from ...data.veg_indices import crop_presence_mask

        if not self.enabled:
            import numpy as np

            return SegResult(mask=np.zeros(rgb.shape[:2], dtype=bool), enabled=False,
                             backend="off")
        return SegResult(mask=crop_presence_mask(rgb), enabled=True, backend="rgb_proxy")
