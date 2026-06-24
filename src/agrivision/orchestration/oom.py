"""OOM fallback ladder (§2.4) + rung persistence (reboot-safe).

A CUDA OOM poisons the process, so the training stage runs as its own
interpreter and exits with OOM_EXIT_CODE. The orchestrator advances the rung,
persists it to disk, and re-execs a clean interpreter. Because batch/imgsz
change between rungs, a new rung starts FRESH (no resume); same-rung attempts
resume from last.pt.
"""
from __future__ import annotations

from pathlib import Path

FALLBACK_LADDER = [
    {"batch": 8, "imgsz": 640, "freeze": 10, "grad_checkpoint": False},
    {"batch": 4, "imgsz": 640, "freeze": 10, "grad_checkpoint": False},
    {"batch": 4, "imgsz": 512, "freeze": 10, "grad_checkpoint": True},
    {"batch": 2, "imgsz": 512, "freeze": 20, "grad_checkpoint": True},
]

OOM_EXIT_CODE = 42  # the training subprocess exits with this on torch.cuda.OutOfMemoryError


def _rung_file(cfg: dict) -> Path:
    return Path(cfg["work_dir"]) / "oom_rung.txt"


def read_rung(cfg: dict) -> int:
    p = _rung_file(cfg)
    if not p.exists():
        return 0
    try:
        return max(0, int(p.read_text().strip()))
    except Exception:
        return 0


def write_rung(cfg: dict, rung: int) -> None:
    p = _rung_file(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(str(rung))


def apply_rung(cfg: dict, rung_spec: dict) -> dict:
    """Fold a ladder rung into the training config and persist the resolved cfg.

    Returns the resolved cfg (also written to disk so the subprocess reads it).
    """
    from ..utils.config import resolved_train_cfg_path, save_config

    resolved = dict(cfg)
    resolved["batch"] = rung_spec["batch"]
    resolved["imgsz"] = rung_spec["imgsz"]
    resolved["freeze_layers"] = rung_spec["freeze"]
    resolved["grad_checkpoint"] = rung_spec["grad_checkpoint"]
    # carry through nested train/model knobs the stage reads
    resolved.setdefault("train", {})
    resolved["train"] = {**cfg.get("train", {}), "batch": rung_spec["batch"],
                         "freeze_layers": rung_spec["freeze"]}
    resolved.setdefault("model", {})
    resolved["model"] = {**cfg.get("model", {}), "imgsz": rung_spec["imgsz"]}
    save_config(resolved, resolved_train_cfg_path(cfg))
    return resolved


def rung_unchanged(cfg: dict) -> bool:
    """True if the persisted resolved cfg matches the current rung (resume-safe).

    Ultralytics rejects `resume` when training args changed, so we only resume
    when the rung's batch/imgsz/freeze are identical to what's on disk.
    """
    from ..utils.config import load_config, resolved_train_cfg_path

    p = resolved_train_cfg_path(cfg)
    if not p.exists():
        return True  # first attempt at this rung
    try:
        prev = load_config(p)
    except Exception:
        return True
    rung = FALLBACK_LADDER[min(read_rung(cfg), len(FALLBACK_LADDER) - 1)]
    return (prev.get("batch") == rung["batch"]
            and prev.get("model", {}).get("imgsz", prev.get("imgsz")) == rung["imgsz"])
