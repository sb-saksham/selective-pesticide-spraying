"""Preflight (§5.3) — free-VRAM + active-dGPU aware.

Checks FREE VRAM (not total) and that the DISCRETE GPU is the active CUDA device
(Optimus laptops can default to the iGPU). `run` refuses to start unless ready.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass

from ..utils.logging import get_logger

log = get_logger("preflight")

# deps whose absence would make a long run fail late instead of early
_REQUIRED_IMPORTS = ["numpy", "cv2", "yaml", "ultralytics", "torch"]


def _imports_ok() -> bool:
    import importlib

    missing = []
    for mod in _REQUIRED_IMPORTS:
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(mod)
    if missing:
        log.warning("missing importable deps: %s", ", ".join(missing))
    return not missing


@dataclass
class ReadinessReport:
    checks: dict

    @property
    def ready(self) -> bool:
        return all(self.checks.values())

    def log(self) -> None:
        for k, v in self.checks.items():
            print(f"[{'PASS' if v else 'FAIL'}] {k}")

    def to_dict(self) -> dict:
        return {"ready": self.ready, "checks": dict(self.checks)}


def preflight(cfg: dict) -> ReadinessReport:
    import psutil

    gpu_ok = False
    free_gb = total_gb = 0.0
    discrete = False
    try:
        import torch

        gpu_ok = torch.cuda.is_available()
        if gpu_ok:
            free, total = torch.cuda.mem_get_info()  # FREE, not total
            free_gb, total_gb = free / 1e9, total / 1e9
            name = torch.cuda.get_device_properties(0).name
            discrete = ("RTX" in name) or ("GeForce" in name) or (total_gb >= 7.0)
    except Exception as e:  # noqa: BLE001
        log.warning("GPU probe failed: %s", e)

    # datasets_ready lives in data layer; import lazily to keep preflight cheap
    try:
        from ..data.download.registry import datasets_ready

        ds_ready = datasets_ready(cfg)
    except Exception as e:  # noqa: BLE001
        log.warning("datasets_ready probe failed (%s); treating as not-ready", e)
        ds_ready = False

    work_dir = cfg.get("work_dir", "./runs")
    try:
        disk_free_gb = shutil.disk_usage(work_dir).free / 1e9
    except Exception:
        import os

        os.makedirs(work_dir, exist_ok=True)
        disk_free_gb = shutil.disk_usage(work_dir).free / 1e9

    min_ram_gb = cfg.get("min_ram_gb", 15)
    min_vram_free_gb = cfg.get("min_vram_free_gb", 6.5)
    checks = {
        "prereqs_confirmed": bool(cfg.get("prereqs_confirmed", False)),
        "gpu_present": gpu_ok,
        "discrete_gpu_active": discrete,
        f"vram_free_gb>={min_vram_free_gb}": free_gb >= min_vram_free_gb,
        f"ram_gb>={min_ram_gb}": psutil.virtual_memory().total / 1e9 >= min_ram_gb,
        "disk_free_gb": disk_free_gb >= cfg.get("min_disk_gb", 80),
        "deps_importable": _imports_ok(),
        "datasets_ready": ds_ready or cfg.get("allow_download", False),
    }
    log.info("VRAM free=%.1fGB total=%.1fGB discrete=%s disk_free=%.1fGB",
             free_gb, total_gb, discrete, disk_free_gb)
    r = ReadinessReport(checks)
    r.log()
    return r
