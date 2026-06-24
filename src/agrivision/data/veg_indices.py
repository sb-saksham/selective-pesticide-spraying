"""Vegetation indices + RGB proxies (§3, §4.5).

Multispectral indices are valid ONLY after radiometric calibration. Uncalibrated
values are display-only and are returned with `calibrated=False` so downstream
consumers can refuse to act on them. Pseudo-NDVI from RGB is a PROXY ONLY,
OOD-caveated, and is never a sole spray basis (the agent enforces this).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS = 1e-6


@dataclass
class IndexResult:
    name: str
    array: np.ndarray
    calibrated: bool
    proxy: bool
    note: str = ""


def ndvi(nir: np.ndarray, red: np.ndarray, calibrated: bool = False) -> IndexResult:
    nir = nir.astype(np.float32)
    red = red.astype(np.float32)
    val = (nir - red) / (nir + red + _EPS)
    return IndexResult("ndvi", np.clip(val, -1, 1), calibrated=calibrated, proxy=False,
                       note="" if calibrated else "UNCALIBRATED — display-only (§4.5)")


def pseudo_ndvi_from_rgb(rgb: np.ndarray) -> IndexResult:
    """RGB->NDVI proxy (green as NIR surrogate). PROXY ONLY, never a sole basis."""
    rgb = rgb.astype(np.float32)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("expected HxWx3 RGB")
    g = rgb[..., 1]
    r = rgb[..., 0]
    val = (g - r) / (g + r + _EPS)
    return IndexResult("pseudo_ndvi", np.clip(val, -1, 1), calibrated=False, proxy=True,
                       note="RGB proxy — OOD-caveated, never sole spray basis (§3)")


def exg(rgb: np.ndarray) -> IndexResult:
    """Excess Green — a robust RGB-only greenness index for crop-presence masks."""
    rgb = rgb.astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    val = 2 * g - r - b
    return IndexResult("exg", val, calibrated=False, proxy=True,
                       note="RGB greenness proxy")


def crop_presence_mask(rgb: np.ndarray, thresh: float = 0.05) -> np.ndarray:
    """Boolean mask of likely-crop pixels (used to derive 'healthy' zone state)."""
    return exg(rgb).array > thresh
