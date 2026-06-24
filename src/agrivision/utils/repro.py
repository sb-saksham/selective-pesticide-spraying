"""Reproducibility + provenance (§9).

Every eval/report embeds report_provenance(). No number is written that wasn't
produced by a real run on this machine.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path


def set_determinism(seed: int) -> None:
    """Global seeds + determinism flags. Best-effort; never raises."""
    import random

    import numpy as np

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    except Exception:
        pass


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


@lru_cache(maxsize=1)
def git_sha() -> str:
    return _run(["git", "rev-parse", "--short", "HEAD"])


def cfg_hash(cfg: dict | None = None) -> str:
    if cfg is None:
        return "unknown"
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def file_sha256(path: str | Path) -> str:
    p = Path(path)
    if not p.exists():
        return "missing"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lock_sha() -> str:
    for name in ("uv.lock", "poetry.lock", "requirements.txt"):
        p = Path(name)
        if p.exists():
            return file_sha256(p)[:12]
    return "missing"


def gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).name
    except Exception:
        pass
    return "cpu"


def driver_ver() -> str:
    out = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    return out.splitlines()[0] if out and out != "unknown" else "unknown"


def cuda_ver() -> str:
    try:
        import torch

        return str(torch.version.cuda)
    except Exception:
        return "unknown"


def trt_ver() -> str:
    try:
        import tensorrt

        return str(tensorrt.__version__)
    except Exception:
        return "absent"


def report_provenance(cfg: dict | None = None) -> dict:
    """Provenance block embedded in every report (§9)."""
    return {
        "git_sha": git_sha(),
        "config_hash": cfg_hash(cfg),
        "lockfile_sha": lock_sha(),
        "gpu": gpu_name(),
        "driver": driver_ver(),
        "cuda": cuda_ver(),
        "trt": trt_ver(),
    }
