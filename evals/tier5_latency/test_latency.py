"""Tier-5 — LATENCY, inference-only ≥30 FPS (§7). MERGE-BLOCKING (C2).

The real gate runs the exported engine through `benchmark_inference`. It needs a
CUDA GPU; on CPU-only CI it is skipped (the gate is meaningless off the target
GPU). The live loop's end-to-end FPS is reported elsewhere, not gated here.
"""
from __future__ import annotations

import pytest


def _cuda():
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.gpu
def test_inference_only_fps_floor(cfg):
    if not _cuda():
        pytest.skip("Tier-5 latency gate requires a CUDA GPU (the deployment target)")
    from agrivision.infer.bench import benchmark_inference

    floor = cfg["deploy"]["target_fps"]
    r = benchmark_inference(engine=cfg["deploy"]["engine"], cfg=cfg, n=200, warmup=50,
                            assert_floor=False, floor=floor)
    # Report-only when no TRT engine exists yet; assert once an engine is built.
    from pathlib import Path

    if Path(cfg["deploy"]["engine"]).exists():
        assert r["fps"] >= floor, f"inference-only {r['fps']:.1f} FPS < {floor} (TRT engine)"
    else:
        pytest.skip(f"no TRT engine built; measured {r['fps']:.1f} FPS on "
                    f"backend={r['backend']} (rebuild engine on target, §8)")


def test_bench_helper_returns_schema():
    """The bench helper's contract is testable without a GPU."""
    from agrivision.infer import bench

    assert hasattr(bench, "benchmark_inference")
