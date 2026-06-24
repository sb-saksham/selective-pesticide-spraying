"""Stage 30 — detector training (§5.5), multi-day + restartable, no disk blow-up.

Runs in its OWN interpreter (spawned by the orchestrator). On a CUDA OOM it exits
with OOM_EXIT_CODE (42); the orchestrator advances the fallback rung and re-execs
a fresh interpreter. `save_period:-1` keeps only last.pt+best.pt (refreshed each
epoch) so resume loses <=1 epoch with NO per-epoch file pileup.

This stage reads the RUNG-RESOLVED config that the orchestrator wrote to disk, so
batch/imgsz/freeze already reflect the current ladder rung.
"""
from __future__ import annotations

import sys
from pathlib import Path

from ..orchestration.oom import rung_unchanged
from ..utils.logging import get_logger
from ..utils.repro import set_determinism
from ._base import stage_cli

log = get_logger("stage.train_detector")


def _work(cfg: dict) -> Path:
    return Path(cfg.get("work_dir", "./runs"))


def resolve_weights(cfg: dict) -> str:
    """Resume from last.pt if present (same rung), else the base weights."""
    last = _work(cfg) / "detector" / "weights" / "last.pt"
    if last.exists() and rung_unchanged(cfg):
        return str(last)
    return cfg.get("model", {}).get("detector", {}).get("weights", "yolov8s.pt")


def last_ckpt_exists(cfg: dict) -> bool:
    return (_work(cfg) / "detector" / "weights" / "last.pt").exists()


def _get(cfg: dict, *keys, default=None):
    for k in keys:
        if k in cfg and cfg[k] is not None:
            return cfg[k]
    return default


def main(cfg: dict) -> None:
    import torch
    from ultralytics import YOLO

    set_determinism(cfg.get("seed", 1337))

    train = cfg.get("train", {})
    model_cfg = cfg.get("model", {})
    data_yaml = cfg.get("data", {}).get("yaml")
    if not data_yaml or not Path(data_yaml).exists():
        raise SystemExit(f"data yaml missing ({data_yaml}); run stage 20 first.")

    imgsz = _get(cfg, "imgsz", default=model_cfg.get("imgsz", 640))
    batch = _get(cfg, "batch", default=train.get("batch", 8))
    epochs = train.get("epochs", cfg.get("epochs", 100))
    workers = train.get("workers", 8)
    freeze = _get(cfg, "freeze_layers", default=train.get("freeze_layers", 10))
    resume = bool(train.get("resume", True) and last_ckpt_exists(cfg) and rung_unchanged(cfg))

    log.info("train: imgsz=%s batch=%s epochs=%s freeze=%s resume=%s",
             imgsz, batch, epochs, freeze, resume)

    try:
        model = YOLO(resolve_weights(cfg))
        model.train(
            data=data_yaml, imgsz=imgsz, epochs=epochs, batch=batch,
            amp=True, cache=False, workers=workers,
            save_period=-1,                      # last.pt + best.pt only; no epoch_*.pt pileup
            resume=resume,
            # ABSOLUTE project path: a relative project gets nested under
            # Ultralytics' default runs_dir (runs/detect/...), hiding best.pt from
            # the rest of the pipeline. Absolute keeps it at <work_dir>/detector.
            project=str(_work(cfg).resolve()), name="detector", exist_ok=True,
            freeze=freeze, deterministic=True, patience=train.get("patience", 30),
            plots=False, verbose=True,
        )
    except torch.cuda.OutOfMemoryError:
        log.error("CUDA OOM in train_detector — exiting %d for the OOM ladder.", 42)
        torch.cuda.empty_cache()
        sys.exit(42)  # OOM_EXIT_CODE -> orchestrator advances the rung


if __name__ == "__main__":
    stage_cli(main)
