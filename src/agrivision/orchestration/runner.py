"""Orchestrator (§5.4) — subprocess isolation + persisted OOM ladder.

Each stage runs in its own interpreter: an OOM/segfault can't poison the
orchestrator. The detector stage is wrapped in the OOM fallback ladder.
"""
from __future__ import annotations

import subprocess
import sys
import time

from ..utils.logging import get_logger
from .oom import FALLBACK_LADDER, OOM_EXIT_CODE, apply_rung, read_rung, write_rung
from .preflight import preflight
from .sentinels import (
    STAGE_MODULE,
    done,
    inputs_ready,
    mark_done,
    resolve,
)

log = get_logger("runner")


def _run_subprocess(module: str, cfg_path: str) -> int:
    """Each stage in its own interpreter (§5.4)."""
    log.info("-> spawning stage module %s", module)
    return subprocess.call([sys.executable, "-m", module, "--config", cfg_path])


def _train_with_oom_ladder(cfg: dict) -> None:
    rung = read_rung(cfg)  # persisted in runs/oom_rung.txt (reboot-safe)
    while rung < len(FALLBACK_LADDER):
        spec = FALLBACK_LADDER[rung]
        log.info("train_detector rung %d/%d: %s", rung, len(FALLBACK_LADDER) - 1, spec)
        apply_rung(cfg, spec)  # writes resolved train cfg to disk
        from ..utils.config import resolved_train_cfg_path

        rc = _run_subprocess("agrivision.stages.train_detector", str(resolved_train_cfg_path(cfg)))
        if rc == 0:
            return
        if rc == OOM_EXIT_CODE:
            rung += 1
            write_rung(cfg, rung)  # next rung -> fresh process next loop
            log.warning("OOM at rung %d; advancing to rung %d", rung - 1, rung)
            continue
        raise SystemExit(
            f"train_detector failed (rc={rc}); not an OOM — stopping for inspection")
    raise SystemExit("Exhausted OOM fallback ladder; reduce model size / imgsz further.")


def _wait_for_datasets(cfg: dict, poll_s: int = 30) -> None:
    """--wait: poll datasets_ready so you can launch before a slow copy finishes."""
    from ..data.download.registry import datasets_ready

    if cfg.get("allow_download", False):
        return
    while not datasets_ready(cfg):
        log.info("datasets not ready yet; waiting %ds (drop auth-gated sets in %s)…",
                 poll_s, cfg.get("data", {}).get("manual_stage_dir", "data/manual_stage"))
        time.sleep(poll_s)


def run(cfg: dict, stages: str = "all", resume: bool = True, force: bool = False,
        wait: bool = False) -> None:
    if wait:
        _wait_for_datasets(cfg)
    report = preflight(cfg)
    if not report.ready:
        raise SystemExit("Not ready — see report above.")

    for stage in resolve(stages):
        if done(stage, cfg) and not force:
            log.info("[skip] %s (sentinel present)", stage)
            continue
        if not inputs_ready(stage, cfg) and not force:
            raise SystemExit(
                f"{stage}: upstream stage incomplete. Run earlier stages first or use --force.")

        log.info("=== STAGE %s ===", stage)
        if stage == "30_train_detector":
            _train_with_oom_ladder(cfg)
        else:
            rc = _run_subprocess(STAGE_MODULE[stage], cfg["path"])
            if rc != 0:
                raise SystemExit(f"{stage} failed (rc={rc})")
        mark_done(stage, cfg)
        log.info("=== STAGE %s DONE ===", stage)

    log.info("pipeline complete for stages=%s", stages)
