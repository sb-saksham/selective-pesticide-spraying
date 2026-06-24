"""Shared stage entrypoint plumbing.

Each stage module exposes `main(cfg)` and is runnable as
`python -m agrivision.stages.<name> --config <path>` (how the orchestrator spawns
it in an isolated interpreter, §5.4).
"""
from __future__ import annotations

import argparse

from ..utils.config import load_config
from ..utils.logging import get_logger


def stage_cli(main_fn):
    """Wrap a main(cfg) into a CLI that parses --config and runs it."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    log = get_logger(main_fn.__module__.split(".")[-1])
    log.info("stage start: %s (config=%s)", main_fn.__module__, args.config)
    main_fn(cfg)
    log.info("stage ok: %s", main_fn.__module__)
