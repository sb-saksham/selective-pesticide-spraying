"""Stage DAG + idempotent `.done` sentinels (§5.2).

A stage runs only if its inputs' sentinels exist and its own is missing (or
--force). Each sentinel records a small provenance JSON so a resumed run can
explain *why* it skipped.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

# DAG order (§5.2). 00_preflight is enforced by the runner, not a subprocess.
STAGE_ORDER = [
    "10_data",
    "20_preprocess",
    "30_train_detector",
    "40_train_aux",
    "50_eval",
    "60_export_trt",
    "70_validate_trt",
    "80_live_demo",
]

STAGE_MODULE = {
    "10_data": "agrivision.stages.data",
    "20_preprocess": "agrivision.stages.preprocess",
    "30_train_detector": "agrivision.stages.train_detector",
    "40_train_aux": "agrivision.stages.train_aux",
    "50_eval": "agrivision.stages.eval",
    "60_export_trt": "agrivision.stages.export_trt",
    "70_validate_trt": "agrivision.stages.validate_trt",
    "80_live_demo": "agrivision.stages.live_demo",
}

# each stage depends on the immediately preceding one
STAGE_DEPS = {s: ([] if i == 0 else [STAGE_ORDER[i - 1]]) for i, s in enumerate(STAGE_ORDER)}


def _sentinel_dir(cfg: dict) -> Path:
    return Path(cfg["work_dir"]) / "sentinels"


def sentinel_path(stage: str, cfg: dict) -> Path:
    return _sentinel_dir(cfg) / f"{stage}.done"


def done(stage: str, cfg: dict) -> bool:
    return sentinel_path(stage, cfg).exists()


def mark_done(stage: str, cfg: dict, extra: dict | None = None) -> None:
    from ..utils.repro import report_provenance

    p = sentinel_path(stage, cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"stage": stage, "ts": time.time(), "provenance": report_provenance(cfg)}
    if extra:
        payload["extra"] = extra
    p.write_text(json.dumps(payload, indent=2))


def clear(stage: str, cfg: dict) -> None:
    p = sentinel_path(stage, cfg)
    if p.exists():
        p.unlink()


def resolve(stages: str | list[str]) -> list[str]:
    """Map the CLI --stages value to an ordered, valid stage list."""
    if stages == "all" or stages is None:
        return list(STAGE_ORDER)
    if isinstance(stages, str):
        stages = [s.strip() for s in stages.split(",") if s.strip()]
    out = []
    for s in stages:
        s = _canonical(s)
        if s not in STAGE_MODULE:
            raise SystemExit(f"unknown stage '{s}'. valid: {', '.join(STAGE_ORDER)}")
        out.append(s)
    # keep DAG order
    return [s for s in STAGE_ORDER if s in out]


def _canonical(name: str) -> str:
    """Accept either '30_train_detector' or 'train_detector'."""
    if name in STAGE_MODULE:
        return name
    for s in STAGE_ORDER:
        if s.split("_", 1)[1] == name:
            return s
    return name


def inputs_ready(stage: str, cfg: dict) -> bool:
    return all(done(dep, cfg) for dep in STAGE_DEPS.get(stage, []))
