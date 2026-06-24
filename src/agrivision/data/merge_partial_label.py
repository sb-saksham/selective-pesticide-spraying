"""Partial-label-aware merge (§4.3).

A weed-only source does NOT exhaustively label diseases/pests; treating their
absence as a background-negative teaches the model to MISS them. Policy: each
image carries the set of classes its source labels exhaustively; the detection
loss IGNORES (zero gradient) classes outside that set for that image.

If the chosen detector can't express per-image ignore-classes natively (vanilla
Ultralytics cannot), the documented fallback is SPECIALIST DETECTORS
(weed / disease+pest) + score-level ensemble. The policy is selected in config
(`data.partial_label_policy`). This module provides:
  - per-image labeled/ignored class computation,
  - a masked classification-loss helper (used by Tier-0 unit tests and the
    custom-head training path),
  - a router that returns which policy to apply and emits an honest warning when
    'ignore_unlabeled' is requested but the backend can't honour it.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..utils.logging import get_logger

log = get_logger("data.merge")

NUM_CLASSES = 10
ALL_CLASSES = set(range(NUM_CLASSES))


@dataclass
class ImageLabelScope:
    stem: str
    source: str
    labeled_classes: set[int]   # exhaustively labelled by this source

    @property
    def ignored_classes(self) -> set[int]:
        return ALL_CLASSES - self.labeled_classes


def scope_for(stem: str, source: str, labeled_classes) -> ImageLabelScope:
    return ImageLabelScope(stem=stem, source=source,
                           labeled_classes=set(int(c) for c in labeled_classes))


def class_ignore_mask(labeled_classes, num_classes: int = NUM_CLASSES):
    """Return a length-`num_classes` mask: 1.0 where the class is supervised
    (labelled exhaustively by the source), 0.0 where it must be ignored.

    Returns a numpy array (no torch dependency at import time).
    """
    import numpy as np

    mask = np.zeros(num_classes, dtype=np.float32)
    for c in labeled_classes:
        if 0 <= int(c) < num_classes:
            mask[int(c)] = 1.0
    return mask


def masked_bce_loss(logits, targets, labeled_classes):
    """Binary-cross-entropy over classes, zeroing gradient on ignored classes.

    logits, targets: torch tensors shaped (..., num_classes).
    Unlabelled classes contribute ZERO to the loss (not a background-negative).
    """
    import torch
    import torch.nn.functional as F

    num_classes = logits.shape[-1]
    mask = torch.as_tensor(class_ignore_mask(labeled_classes, num_classes),
                           dtype=logits.dtype, device=logits.device)
    per = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    per = per * mask
    denom = mask.sum().clamp_min(1.0)
    return per.sum() / denom


def resolve_policy(cfg: dict) -> str:
    """Return the effective partial-label policy, warning if a request can't be
    honoured by the active detector backend.
    """
    policy = cfg.get("data", {}).get("partial_label_policy", "ignore_unlabeled")
    if policy == "ignore_unlabeled":
        log.info(
            "partial-label policy = ignore_unlabeled. Vanilla Ultralytics cannot "
            "express per-image ignore-classes; for the merged multi-source run "
            "either (a) train per-source on its exhaustively-labelled classes and "
            "ensemble, or (b) use the custom masked-loss head. Single-source "
            "synthetic smoke runs are unaffected (every class is labelled).")
    elif policy == "specialist_ensemble":
        log.info("partial-label policy = specialist_ensemble (weed / disease+pest "
                 "specialists + score-level ensemble).")
    else:
        raise SystemExit(f"unknown partial_label_policy '{policy}'")
    return policy
