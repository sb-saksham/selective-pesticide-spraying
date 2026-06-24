"""Tier-0 — unit (shapes / losses / index math / partial-label masking) (§7)."""
from __future__ import annotations

import numpy as np
import pytest


def test_partial_label_mask_ignores_unlabeled():
    from agrivision.data.merge_partial_label import class_ignore_mask

    mask = class_ignore_mask([0, 2, 5], num_classes=10)
    assert mask.sum() == 3
    assert mask[0] == 1.0 and mask[2] == 1.0 and mask[5] == 1.0
    assert mask[1] == 0.0 and mask[9] == 0.0  # unlabeled -> ignored (no gradient)


def test_masked_bce_zeroes_ignored_classes():
    torch = pytest.importorskip("torch")
    from agrivision.data.merge_partial_label import masked_bce_loss

    logits = torch.zeros(1, 10, requires_grad=True)
    targets = torch.zeros(1, 10)
    targets[0, 1] = 1.0  # a class this source does NOT label
    # source labels only class 0 -> loss must ignore class 1 entirely
    loss = masked_bce_loss(logits, targets, labeled_classes=[0])
    loss.backward()
    # gradient on the ignored class 1 must be exactly zero
    assert torch.allclose(logits.grad[0, 1], torch.tensor(0.0))
    assert not torch.allclose(logits.grad[0, 0], torch.tensor(0.0))


def test_ndvi_math_bounds():
    from agrivision.data.veg_indices import ndvi, pseudo_ndvi_from_rgb

    nir = np.array([[100.0, 0.0]], dtype=np.float32)
    red = np.array([[0.0, 100.0]], dtype=np.float32)
    r = ndvi(nir, red)
    assert r.array[0, 0] == pytest.approx(1.0, abs=1e-3)
    assert r.array[0, 1] == pytest.approx(-1.0, abs=1e-3)
    assert r.calibrated is False  # uncalibrated -> display-only (§4.5)

    rgb = (np.random.default_rng(0).random((8, 8, 3)) * 255).astype(np.uint8)
    p = pseudo_ndvi_from_rgb(rgb)
    assert p.proxy is True and -1.0 <= p.array.min() <= p.array.max() <= 1.0


def test_calibration_refuses_without_panel():
    from agrivision.data.calibration import identity_calibration

    cal = identity_calibration()
    vals, calibrated = cal.apply("red", np.array([100.0]))
    assert calibrated is False  # no panel -> never claims calibrated


def test_fusion_stem_shapes_and_modality_dropout():
    torch = pytest.importorskip("torch")
    from agrivision.models.fusion_stem import FusionStem, ModalitySpec

    spec = ModalitySpec(rgb=3, thermal=1, ms_bands=6)
    stem = FusionStem(spec, out_ch=16, modality_dropout=0.5)
    x = torch.randn(2, spec.total_in, 32, 32)
    presence = torch.ones(2, 3)
    feat, conf = stem.eval()(x, presence)
    assert feat.shape == (2, 16, 32, 32)
    assert conf.shape == (2, 1)
    assert torch.all(conf <= 1.0) and torch.all(conf > 0.0)


def test_confidence_attenuates_when_modality_missing():
    torch = pytest.importorskip("torch")
    from agrivision.models.fusion_stem import FusionStem

    stem = FusionStem(out_ch=8).eval()
    full = stem.confidence_scale(torch.ones(1, 3))
    rgb_only = stem.confidence_scale(torch.tensor([[1.0, 0.0, 0.0]]))
    assert rgb_only.item() < full.item()  # missing modality -> lower confidence (§3)


def test_reference_multitask_handles_any_modality_subset():
    torch = pytest.importorskip("torch")
    from agrivision.models.backbone_multitask import ReferenceMultiTaskNet

    net = ReferenceMultiTaskNet(width=16).eval()
    x = torch.randn(2, net.stem.spec.total_in, 64, 64)
    for presence in (torch.ones(2, 3), torch.tensor([[1.0, 0, 0], [1.0, 1.0, 0]])):
        out = net(x, presence)
        assert out["det_logits"].shape == (2, 10)
        assert out["stress"].shape == (2,)


def test_detection_severity_monotone():
    from agrivision.models.heads.det import _severity

    assert _severity(0.5, 0.9) > _severity(0.5, 0.3)
    assert _severity(0.5, 0.9) >= _severity(0.1, 0.9)
    assert 0.0 <= _severity(1.0, 1.0) <= 1.0
