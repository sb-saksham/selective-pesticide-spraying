"""Stage 60 — export (§8). Build the TensorRT FP16 engine ON THIS LAPTOP.

The engine is device+driver+TRT specific (rebuild if any change). If TensorRT
isn't available we fall back to an ONNX export (the §10 ONNX Runtime fallback) and
record honestly that no .engine was built — Tier-5 then benchmarks whatever
backend exists and labels it.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..utils.logging import get_logger
from ..utils.repro import report_provenance
from ._base import stage_cli

log = get_logger("stage.export")


def _best(cfg: dict) -> Path:
    return Path(cfg.get("work_dir", "./runs")) / "detector" / "weights" / "best.pt"


def _have_tensorrt() -> bool:
    try:
        import tensorrt  # noqa: F401

        return True
    except Exception:
        return False


def main(cfg: dict) -> None:
    best = _best(cfg)
    if not best.exists():
        raise SystemExit(f"no trained best.pt at {best}; run stage 30 first.")

    exports = Path("exports")
    exports.mkdir(parents=True, exist_ok=True)
    imgsz = cfg.get("model", {}).get("imgsz", 640)
    from ultralytics import YOLO

    m = YOLO(str(best))
    result = {"provenance": report_provenance(cfg), "imgsz": imgsz}

    if _have_tensorrt():
        log.info("exporting TensorRT FP16 engine (imgsz=%d)…", imgsz)
        path = m.export(format="engine", half=True, imgsz=imgsz, device=0)
        engine_path = Path(cfg.get("deploy", {}).get("engine", "exports/agrivision_fp16.engine"))
        engine_path.parent.mkdir(parents=True, exist_ok=True)
        Path(path).replace(engine_path)
        result.update({"backend": "tensorrt", "engine": str(engine_path)})
        log.info("engine -> %s", engine_path)
    else:
        log.warning("TensorRT not available — exporting ONNX (ONNX Runtime fallback, §10). "
                    "No .engine built on this machine; rebuild on the target with TRT.")
        path = m.export(format="onnx", half=False, imgsz=imgsz, opset=12)
        onnx_path = Path("exports/agrivision.onnx")
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        Path(path).replace(onnx_path)
        result.update({"backend": "onnxruntime", "onnx": str(onnx_path),
                       "engine": None,
                       "note": "TRT engine NOT built here (tensorrt absent); §8 rebuild required"})

    (exports / "export_report.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    stage_cli(main)
