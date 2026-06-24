"""Config loading + the resolved-train-config write path used by the OOM ladder.

A Config is just a dict with a couple of conveniences:
  - the originating file path is recorded under cfg["path"] so subprocess stages
    can be re-invoked with `--config <path>`.
  - nested access via cfg["a"]["b"] works as usual; .get with default helps the
    preflight gate read optional keys.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict:
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"config not found: {p}")
    with open(p) as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}
    cfg["path"] = str(p)
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    out = copy.deepcopy(cfg)
    out.pop("path", None)  # don't persist the self-reference
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        yaml.safe_dump(out, f, sort_keys=False)


def resolved_train_cfg_path(cfg: dict) -> Path:
    """Where the OOM ladder writes the rung-resolved training config."""
    return Path(cfg["work_dir"]) / "resolved_train.yaml"


def deep_get(cfg: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = cfg
    for key in dotted.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur
