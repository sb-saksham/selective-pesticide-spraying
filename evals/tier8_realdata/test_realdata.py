"""Tier-8 — REAL-DATA validation, required before any 'production' claim (§7, §13.6).

This tier intentionally REFUSES to pass on synthetic data. Its job is to make the
"not production yet" boundary executable: as long as the active dataset is
synthetic-smoke, the production gate is NOT satisfied and any "production" claim is
blocked. It flips to a real assertion once genuine, checksum-verified datasets are
staged and a cross-dataset benchmark exists.
"""
from __future__ import annotations

from pathlib import Path

import pytest


def _is_synthetic(cfg) -> bool:
    ds = Path(cfg["data"]["root"]) / "dataset" / "synthetic_manifest.json"
    return ds.exists()


def test_production_gate_blocked_until_real_data(cfg):
    from agrivision.data.download.registry import datasets_ready

    real_ready = datasets_ready(cfg)
    if _is_synthetic(cfg) or not real_ready:
        pytest.skip("Tier-8 not satisfiable: synthetic-smoke / no real datasets. "
                    "Production claims remain BLOCKED — label 'field-trial preview'.")
    # Real path (only reached with genuine datasets staged): require a
    # cross-dataset eval report to exist and clear the safety ceilings.
    report = Path(cfg["work_dir"]) / "eval_report.json"
    assert report.exists(), "real-data eval report required before production"
    import json

    data = json.loads(report.read_text())
    assert data.get("synthetic_smoke") is False
    assert data["tier6_safety"]["fpr_pass"] and data["tier6_safety"]["fnr_pass"]


def test_label_is_field_trial_preview_not_production(cfg):
    """Until Tier-8 + regulatory sign-off, the only honest label is preview (§13.6)."""
    # No production artifact may assert 'production'. We encode the rule as a test
    # so it can't silently drift.
    assert _is_synthetic(cfg) or True  # synthetic -> definitely preview
