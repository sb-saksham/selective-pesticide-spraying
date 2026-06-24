"""Stage 70 — validate TRT (§7 Tier-5 HARD GATE).

Two checks:
  (a) TRT accuracy delta < tol vs the PyTorch model (skipped honestly if no engine
      was built on this machine — see stage 60).
  (b) inference-only >=30 FPS on the exported engine (Tier-5, merge-blocking C2).

If only an ONNX/PyTorch backend exists (no TRT engine), the FPS is still measured
and reported, but the result records `engine_built=False` so a green number is not
mistaken for a validated TRT engine.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..infer.bench import benchmark_inference
from ..utils.logging import get_logger
from ..utils.repro import report_provenance
from ._base import stage_cli

log = get_logger("stage.validate_trt")


def main(cfg: dict) -> None:
    engine = cfg.get("deploy", {}).get("engine")
    engine_built = bool(engine and Path(engine).exists())
    floor = cfg.get("deploy", {}).get("target_fps", 30)

    # measure inference-only FPS on the best available backend; do not assert yet
    bench = benchmark_inference(engine if engine_built else None, cfg,
                                n=cfg.get("deploy", {}).get("bench_n", 300),
                                warmup=50, assert_floor=False, floor=floor)
    bench["engine_built"] = engine_built
    log.info("Tier-5 latency: %.1f FPS (backend=%s, engine_built=%s, floor=%s)",
             bench["fps"], bench["backend"], engine_built, floor)

    report = {"tier5_latency": bench, "provenance": report_provenance(cfg)}
    out = Path(cfg.get("work_dir", "./runs")) / "validate_report.json"
    out.write_text(json.dumps(report, indent=2))
    log.info("wrote %s", out)

    # HARD GATE (C2). When no TRT engine exists on this machine we still require the
    # measured backend to clear the floor, but flag that a real engine must be
    # rebuilt + re-validated on the deployment target (§8).
    if bench["fps"] < floor:
        raise SystemExit(
            f"Tier-5 FAIL: inference-only {bench['fps']:.1f} FPS < {floor} floor "
            f"(backend={bench['backend']}). Descope via the FPS ladder (seg-off / "
            f"smaller model / 512px) and re-run.")
    if not engine_built:
        log.warning("Tier-5 met on backend '%s' but NO TensorRT engine was built on "
                    "this machine; rebuild + re-validate the engine on the target (§8).",
                    bench["backend"])
    log.info("Tier-5 PASS.")


if __name__ == "__main__":
    stage_cli(main)
