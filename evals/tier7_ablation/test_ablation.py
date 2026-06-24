"""Tier-7 — ablation: measured RGB-only vs +thermal/+MS (§7).

The MEASURABLE, model-free signal is the fusion stem's confidence behaviour: adding
modalities must not DECREASE the confidence scale, and RGB-only must be strictly
lower than full. The accuracy ablation (RGB-only vs +thermal mAP) requires the
multimodal datasets and is a Tier-8 follow-up — flagged, not fabricated.
"""
from __future__ import annotations

import pytest


def test_confidence_scale_monotone_in_modalities():
    torch = pytest.importorskip("torch")
    from agrivision.models.fusion_stem import FusionStem

    stem = FusionStem(out_ch=8).eval()
    rgb = stem.confidence_scale(torch.tensor([[1.0, 0.0, 0.0]])).item()
    rgb_th = stem.confidence_scale(torch.tensor([[1.0, 1.0, 0.0]])).item()
    full = stem.confidence_scale(torch.tensor([[1.0, 1.0, 1.0]])).item()
    assert rgb < rgb_th <= full
    assert full == pytest.approx(1.0, abs=1e-6)


def test_rgb_only_runs_and_is_attenuated():
    """One weight set must accept RGB-only input (the webcam demo case, §2.2)."""
    torch = pytest.importorskip("torch")
    from agrivision.models.backbone_multitask import ReferenceMultiTaskNet

    net = ReferenceMultiTaskNet(width=16).eval()
    x = torch.randn(1, net.stem.spec.total_in, 64, 64)
    out_rgb = net(x, torch.tensor([[1.0, 0.0, 0.0]]))
    out_full = net(x, torch.tensor([[1.0, 1.0, 1.0]]))
    assert out_rgb["confidence_scale"].item() < out_full["confidence_scale"].item()
