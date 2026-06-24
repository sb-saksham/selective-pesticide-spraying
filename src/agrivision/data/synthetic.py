"""Synthetic dataset generator (§7 Tier-2 — SMOKE TEST, labelled 'not proof').

This exists so the FULL DAG (train -> eval -> export -> validate -> live) can run
end-to-end ON THIS LAPTOP without the auth-gated real datasets, producing REAL
(but synthetic) numbers that are honestly labelled `synthetic_smoke=True` and are
NEVER presented as accuracy evidence. Real numbers require Tier-1/Tier-8 on the
genuine datasets.

It draws coloured blobs for each problem class on a textured "field" background,
in YOLO detection format, split by synthetic plot id (so plot-level splitting is
exercised, §4.4). A `source` tag per image records which classes it labels
exhaustively (here: all of them) so the partial-label merge has data to operate on.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ..utils.logging import get_logger

log = get_logger("data.synthetic")

# distinctive BGR colour per problem class so a tiny model can actually learn it
_CLASS_COLORS = {
    0: (40, 200, 40),    # weed - green
    1: (30, 120, 200),   # leaf_blight - orange/brown
    2: (40, 40, 200),    # leaf_rust - red
    3: (220, 220, 220),  # powdery_mildew - white
    4: (200, 40, 200),   # aphid - magenta
    5: (40, 200, 200),   # caterpillar - yellow
    6: (120, 40, 40),    # bacterial_spot - dark blue
    7: (160, 160, 40),   # nutrient (non-pesticide) - teal
    8: (200, 120, 40),   # water_stress (non-pesticide) - blue
    9: (90, 90, 90),     # mechanical (non-pesticide) - grey
}


def _field_background(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    # green-ish soil/canopy texture
    base = np.array([60, 110, 70], dtype=np.float32)
    img = base + rng.normal(0, 18, size=(h, w, 3)).astype(np.float32)
    # add some low-freq lighting variation
    yy, xx = np.mgrid[0:h, 0:w]
    light = 25 * np.sin(2 * math.pi * xx / w + rng.uniform(0, 6.28))
    img += light[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def _draw_blob(img: np.ndarray, cx: int, cy: int, r: int, color, rng) -> None:
    h, w = img.shape[:2]
    y0, y1 = max(0, cy - r), min(h, cy + r)
    x0, x1 = max(0, cx - r), min(w, cx + r)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    patch = img[y0:y1, x0:x1].astype(np.float32)
    col = np.array(color, dtype=np.float32) + rng.normal(0, 12, size=3)
    patch[mask] = 0.65 * patch[mask] + 0.35 * col
    img[y0:y1, x0:x1] = np.clip(patch, 0, 255).astype(np.uint8)


def generate(out_dir: str | Path, n_plots: int = 6, per_plot: int = 12,
             imgsz: int = 640, seed: int = 1337,
             classes: list[int] | None = None,
             healthy_fraction: float = 0.25) -> dict:
    """Write a YOLO-detection synthetic dataset. Returns a manifest dict.

    healthy_fraction of images contain NO problem blobs (empty label file) so the
    safety test (healthy -> zero spray) has genuine healthy examples.
    """
    import cv2

    classes = classes if classes is not None else list(range(10))
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    records = []
    for plot in range(n_plots):
        for k in range(per_plot):
            stem = f"plot{plot:02d}_img{k:03d}"
            img = _field_background(rng, imgsz, imgsz)
            labels: list[tuple[int, float, float, float, float]] = []
            healthy = rng.random() < healthy_fraction
            if not healthy:
                n_obj = rng.integers(1, 4)
                for _ in range(n_obj):
                    cls = int(rng.choice(classes))
                    r = int(rng.integers(imgsz // 16, imgsz // 7))
                    cx = int(rng.integers(r, imgsz - r))
                    cy = int(rng.integers(r, imgsz - r))
                    _draw_blob(img, cx, cy, r, _CLASS_COLORS[cls], rng)
                    bw, bh = 2 * r / imgsz, 2 * r / imgsz
                    labels.append((cls, cx / imgsz, cy / imgsz, bw, bh))
            cv2.imwrite(str(out / "images" / f"{stem}.jpg"), img)
            with open(out / "labels" / f"{stem}.txt", "w") as f:
                for cls, x, y, bw, bh in labels:
                    f.write(f"{cls} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}\n")
            records.append({"stem": stem, "plot": f"plot{plot:02d}",
                            "healthy": healthy,
                            "labeled_classes": classes})

    manifest = {
        "synthetic_smoke": True,            # NEVER an accuracy claim (Tier-2 'not proof')
        "n_images": len(records),
        "n_plots": n_plots,
        "imgsz": imgsz,
        "classes": classes,
        "records": records,
    }
    (out / "synthetic_manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info("synthetic dataset: %d images across %d plots -> %s",
             len(records), n_plots, out)
    return manifest
