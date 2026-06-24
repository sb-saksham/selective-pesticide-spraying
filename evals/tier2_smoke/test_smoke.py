"""Tier-2 — synthetic pre-visual SMOKE TEST, labelled 'not proof' (§7)."""
from __future__ import annotations


def test_synthetic_generation_smoke(tmp_path):
    from agrivision.data.synthetic import generate

    manifest = generate(tmp_path / "ds", n_plots=3, per_plot=4, imgsz=128, seed=1)
    assert manifest["synthetic_smoke"] is True  # NEVER an accuracy claim
    assert manifest["n_images"] == 12
    # images + labels written
    assert len(list((tmp_path / "ds" / "images").glob("*.jpg"))) == 12
    assert len(list((tmp_path / "ds" / "labels").glob("*.txt"))) == 12


def test_some_images_are_healthy_empty_labels(tmp_path):
    from agrivision.data.synthetic import generate

    generate(tmp_path / "ds", n_plots=4, per_plot=8, imgsz=128, seed=2,
             healthy_fraction=0.5)
    labels = list((tmp_path / "ds" / "labels").glob("*.txt"))
    empty = [p for p in labels if p.read_text().strip() == ""]
    assert empty, "expected some healthy (empty-label) images for the safety test"


def test_smoke_is_flagged_not_proof(tmp_path):
    from agrivision.data.synthetic import generate

    m = generate(tmp_path / "ds", n_plots=2, per_plot=2, imgsz=64)
    # the only honest interpretation of synthetic numbers
    assert m["synthetic_smoke"] is True
