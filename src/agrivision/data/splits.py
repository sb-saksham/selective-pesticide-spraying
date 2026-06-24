"""Plot-level splitting (§4.4) — split by field/plot, NEVER random image.

Random-image splits leak: the same plot/lighting/background appears in train and
test, inflating metrics. We group by plot id and assign whole plots to splits.
Cross-dataset eval (train one source, test another) is handled at the dataset
level by the eval stage; this module guarantees no plot straddles a split.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict


def _plot_of(stem: str, explicit: dict | None = None) -> str:
    if explicit and stem in explicit:
        return explicit[stem]
    # convention: '<plot>_<img>' -> first token is the plot id
    return stem.split("_", 1)[0]


def split_by_plot(stems: list[str], ratios=(0.7, 0.15, 0.15), seed: int = 1337,
                  plot_of: dict | None = None) -> dict[str, list[str]]:
    """Assign whole plots to train/val/test deterministically.

    A plot's bucket is decided by a stable hash of (seed, plot) so the split is
    reproducible and no image moves buckets between runs.
    """
    assert abs(sum(ratios) - 1.0) < 1e-6, "ratios must sum to 1"
    by_plot: dict[str, list[str]] = defaultdict(list)
    for s in stems:
        by_plot[_plot_of(s, plot_of)].append(s)

    plots = sorted(by_plot)
    train_t = ratios[0]
    val_t = ratios[0] + ratios[1]
    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for plot in plots:
        frac = _stable_frac(seed, plot)
        bucket = "train" if frac < train_t else ("val" if frac < val_t else "test")
        out[bucket].extend(sorted(by_plot[plot]))
    return out


def _stable_frac(seed: int, plot: str) -> float:
    h = hashlib.sha256(f"{seed}:{plot}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def assert_no_plot_leak(split: dict[str, list[str]], plot_of: dict | None = None) -> None:
    """Raise if any plot appears in more than one split (leakage guard)."""
    seen: dict[str, str] = {}
    for bucket, stems in split.items():
        for s in stems:
            p = _plot_of(s, plot_of)
            if p in seen and seen[p] != bucket:
                raise AssertionError(
                    f"plot leak: '{p}' in both {seen[p]} and {bucket}")
            seen[p] = bucket
