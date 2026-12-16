"""Synthetic drone-flyover demo clip (Tier-2 SMOKE — 'not proof').

A camera moving forward over one long synthetic field, rendered with the same
background + blob generator the smoke detector was trained on. The scene is
scripted so a single run exercises every decision path the agent has:
healthy stretches (derived healthy -> no spray), pesticide classes on the left /
right / both sides (spray, nozzle-targeted), and non-pesticide classes
(fertilizer / irrigation routing, never spray).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils.logging import get_logger
from .synthetic import _CLASS_COLORS, _draw_blob, _field_background

log = get_logger("data.demo_clip")

# (class, x_px, distance_px_along_path, radius_px) — distance is how far the camera
# has to travel before the object reaches the bottom edge of the frame.
_SCENE = [
    (0, 170, 1000, 60), (0, 470, 1080, 50),     # weeds, both sides       -> SPRAY
    (7, 330, 1500, 70),                         # nutrient deficiency     -> FERTILIZE
    (1, 160, 2600, 65), (2, 480, 2650, 55),     # blight + rust           -> SPRAY
    (4, 520, 3700, 60),                         # aphids, right side only -> SPRAY right nozzles
    (8, 170, 4100, 70),                         # water stress            -> IRRIGATE
]


def make_flyover(out: str | Path, seconds: float = 40.0, fps: int = 20, imgsz: int = 640,
                 speed_px: int = 6, seed: int = 7) -> Path:
    import cv2

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(seconds * fps)
    canvas_h = imgsz + speed_px * n_frames
    rng = np.random.default_rng(seed)
    canvas = _field_background(rng, canvas_h, imgsz)
    for cls, x, dist, r in _SCENE:
        y = canvas_h - dist  # camera starts at the bottom of the canvas
        if r <= y < canvas_h - r:
            _draw_blob(canvas, x, y, r, _CLASS_COLORS[cls], rng)

    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (imgsz, imgsz))
    for i in range(n_frames):
        y0 = canvas_h - imgsz - speed_px * i
        writer.write(np.ascontiguousarray(canvas[y0:y0 + imgsz]))
    writer.release()
    log.info("flyover demo clip: %d frames @ %d fps -> %s (synthetic, not proof)",
             n_frames, fps, out)
    return out
