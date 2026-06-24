"""Radiometric calibration (§4.5).

Multispectral indices are only meaningful after radiometric calibration. Until a
per-band gain/offset (from a calibration panel) is supplied, values are flagged
display-only. This module is intentionally conservative: with no calibration
coefficients it refuses to claim calibrated output.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RadiometricCalibration:
    # per-band linear model: reflectance = gain * DN + offset
    gain: dict[str, float] = field(default_factory=dict)
    offset: dict[str, float] = field(default_factory=dict)
    panel_verified: bool = False  # True only when derived from a known panel

    def is_valid(self) -> bool:
        return self.panel_verified and len(self.gain) > 0

    def apply(self, band_name: str, dn: np.ndarray) -> tuple[np.ndarray, bool]:
        """Return (values, calibrated). If no valid coefficients, pass through DN
        and mark calibrated=False so consumers treat it as display-only.
        """
        if band_name in self.gain and self.is_valid():
            g = self.gain[band_name]
            o = self.offset.get(band_name, 0.0)
            return g * dn.astype(np.float32) + o, True
        return dn.astype(np.float32), False


def identity_calibration() -> RadiometricCalibration:
    """No calibration available -> everything is display-only."""
    return RadiometricCalibration(panel_verified=False)
