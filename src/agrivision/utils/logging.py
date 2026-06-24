"""Tiny structured logger — stdlib only, no heavy deps in the hot path."""
from __future__ import annotations

import logging
import sys

_CONFIGURED = False


def get_logger(name: str = "agrivision") -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s",
                                         datefmt="%H:%M:%S"))
        root = logging.getLogger("agrivision")
        root.addHandler(h)
        root.setLevel(logging.INFO)
        root.propagate = False
        _CONFIGURED = True
    return logging.getLogger(name if name.startswith("agrivision") else f"agrivision.{name}")
