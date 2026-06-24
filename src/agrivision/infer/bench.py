"""Inference-only latency benchmark (§7 Tier-5) — the REAL >=30 FPS gate.

Warmup is excluded; a fixed dummy buffer is reused so we measure model forward
(detector predict) only, NOT camera capture / overlay / agent. This is the gate
the contract C2 is judged on — the live loop's end-to-end FPS is reported, not
gated.
"""
from __future__ import annotations

import time

from .preprocess import dummy_input
from .trt_model import TRTModel


def benchmark_inference(engine: str | None, cfg: dict | None = None,
                        n: int = 300, warmup: int = 50, assert_floor: bool = True,
                        floor: float = 30.0) -> dict:
    cfg = cfg or {}
    model = TRTModel(engine, cfg)
    x = dummy_input(cfg.get("model", {}).get("imgsz", 640))

    for _ in range(warmup):
        model(x)

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        torch = None  # type: ignore

    t0 = time.perf_counter()
    for _ in range(n):
        model(x)
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    fps = n / dt if dt > 0 else float("inf")

    result = {"fps": fps, "backend": model.backend, "n": n, "warmup": warmup,
              "floor": floor, "passed": fps >= floor}
    if assert_floor:
        assert fps >= floor, f"inference-only FPS {fps:.1f} < {floor} floor (backend={model.backend})"
    return result
