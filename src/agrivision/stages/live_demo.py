"""Stage 80 — live demo (§6) in non-interactive (CI/offline) mode.

The DAG step validates that the live pipeline runs end-to-end on a video source
and writes an annotated clip. The interactive external-camera demo is
`agrivision live --source 0 --show`. If no sample clip exists we synthesize a
short field-like clip so the stage is self-contained on a headless machine.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..infer.infer_live import live
from ..utils.logging import get_logger
from ._base import stage_cli

log = get_logger("stage.live_demo")


def _ensure_sample_clip(cfg: dict) -> Path:
    sample = Path("samples/field_clip.mp4")
    if sample.exists():
        return sample
    import cv2
    import numpy as np

    from ..data.synthetic import _CLASS_COLORS, _draw_blob, _field_background

    sample.parent.mkdir(parents=True, exist_ok=True)
    imgsz = cfg.get("model", {}).get("imgsz", 640)
    rng = np.random.default_rng(0)
    writer = cv2.VideoWriter(str(sample), cv2.VideoWriter_fourcc(*"mp4v"), 20,
                             (imgsz, imgsz))
    # Temporally coherent so the per-GPS-cell debounce can CONFIRM a decision:
    #   frames 0-29  -> a persistent leaf_blight infestation (same cell) -> spray
    #                   candidate sticks after the debounce window;
    #   frames 30-59 -> healthy crop (no problem) -> NO spray.
    r = imgsz // 9
    cx, cy = imgsz // 2, imgsz // 2
    for i in range(60):
        img = _field_background(rng, imgsz, imgsz)
        if i < 30:  # sustained infestation (class 1 = leaf_blight)
            jx, jy = int(rng.integers(-6, 6)), int(rng.integers(-6, 6))
            _draw_blob(img, cx + jx, cy + jy, r, _CLASS_COLORS[1], rng)
        writer.write(img)
    writer.release()
    log.info("synthesized sample clip -> %s", sample)
    return sample


def main(cfg: dict) -> None:
    clip = _ensure_sample_clip(cfg)
    engine = cfg.get("deploy", {}).get("engine")
    out = Path(cfg.get("work_dir", "./runs")) / "live_demo.mp4"
    summary = live(str(clip), engine, cfg, show=False, save=str(out), max_frames=60)
    log.info("live demo summary: %s", summary)
    (Path(cfg.get("work_dir", "./runs")) / "live_demo_report.json").write_text(
        json.dumps(summary, indent=2))


if __name__ == "__main__":
    stage_cli(main)
