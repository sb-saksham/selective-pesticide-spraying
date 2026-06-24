"""Stage 10 — data (§4).

Idempotent. Behaviour:
  - If the real (incl. auth-gated) datasets are checksum-ready, link/record them.
  - Print exact manual steps for any missing auth-gated set (§4.2).
  - When `allow_download` is set and no real detection data is present, generate a
    SYNTHETIC smoke dataset so the full DAG can run on this laptop. The dataset is
    flagged `synthetic_smoke=True` and is NEVER accuracy evidence (Tier-2).
  - Resolve and log the partial-label policy (§4.3).
"""
from __future__ import annotations

import json
from pathlib import Path

from ..data.download.registry import datasets_ready, print_manual_steps
from ..data.merge_partial_label import resolve_policy
from ..data.synthetic import generate
from ..utils.logging import get_logger
from ._base import stage_cli

log = get_logger("stage.data")


def _dataset_dir(cfg: dict) -> Path:
    return Path(cfg.get("data", {}).get("root", "data")) / "dataset"


def main(cfg: dict) -> None:
    resolve_policy(cfg)
    print_manual_steps(cfg)

    ds_dir = _dataset_dir(cfg)
    ready = datasets_ready(cfg)

    if ready:
        log.info("real datasets checksum-ready; using them (cross-dataset eval applies).")
        # A real merge would convert each source to YOLO format here, recording
        # per-image labeled_classes for the partial-label-aware loss. Left as the
        # documented real path; we do not fabricate converted data.
        marker = ds_dir / "REAL_DATA_PRESENT.txt"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("real datasets present and checksum-verified\n")
        return

    if not cfg.get("allow_download", False):
        raise SystemExit(
            "datasets not ready and allow_download is false. Stage required auth-gated "
            "sets in data/manual_stage/ (see manual steps above), then re-run --wait.")

    # synthetic smoke fallback so the pipeline is runnable end-to-end on this laptop
    classes = list(range(cfg.get("model", {}).get("num_classes", 10)))
    imgsz = cfg.get("model", {}).get("imgsz", 640)
    n_plots = cfg.get("data", {}).get("synthetic_plots", 6)
    per_plot = cfg.get("data", {}).get("synthetic_per_plot", 12)
    log.warning("no real data; generating SYNTHETIC smoke dataset (NOT accuracy "
                "evidence — Tier-2 'not proof').")
    manifest = generate(ds_dir, n_plots=n_plots, per_plot=per_plot, imgsz=imgsz,
                        seed=cfg.get("seed", 1337), classes=classes)
    (ds_dir / "data_stage.json").write_text(json.dumps(
        {"mode": "synthetic_smoke", "n_images": manifest["n_images"],
         "n_plots": manifest["n_plots"]}, indent=2))


if __name__ == "__main__":
    stage_cli(main)
