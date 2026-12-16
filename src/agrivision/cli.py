"""AgriVision Pro CLI (§5.1) — preflight | run | live | export.

    agrivision preflight --config configs/laptop_4070.yaml
    agrivision run --config configs/laptop_4070.yaml --stages all --resume --wait
    agrivision run --config configs/laptop_4070.yaml --stages train_detector --resume
    agrivision live --source 0 --engine exports/agrivision_fp16.engine --show
    agrivision export --config configs/laptop_4070.yaml
"""
from __future__ import annotations

import argparse
import sys

from .utils.config import load_config
from .utils.logging import get_logger

log = get_logger("cli")


def _add_config(p):
    p.add_argument("--config", default="configs/laptop_4070.yaml")


def cmd_preflight(args) -> int:
    from .orchestration.preflight import preflight

    cfg = load_config(args.config)
    return 0 if preflight(cfg).ready else 1


def cmd_run(args) -> int:
    from .orchestration.runner import run

    cfg = load_config(args.config)
    run(cfg, stages=args.stages, resume=args.resume, force=args.force, wait=args.wait)
    return 0


def cmd_live(args) -> int:
    from .infer.infer_live import live

    cfg = load_config(args.config)
    summary = live(args.source, args.engine or cfg.get("deploy", {}).get("engine"),
                   cfg, show=args.show, save=args.save, max_frames=args.max_frames,
                   pace=args.pace)
    print(summary)
    return 0


def cmd_export(args) -> int:
    from .stages.export_trt import main as export_main

    cfg = load_config(args.config)
    export_main(cfg)
    return 0


def cmd_bench(args) -> int:
    from .infer.bench import benchmark_inference

    cfg = load_config(args.config)
    r = benchmark_inference(args.engine or cfg.get("deploy", {}).get("engine"), cfg,
                            n=args.n, warmup=args.warmup, assert_floor=False,
                            floor=cfg.get("deploy", {}).get("target_fps", 30))
    print(r)
    return 0 if r["passed"] else 1


def cmd_demo_clip(args) -> int:
    from .data.demo_clip import make_flyover

    print(make_flyover(args.out, seconds=args.seconds))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agrivision",
                                     description="AgriVision Pro v3.1")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("preflight", help="verify the machine before a long run")
    _add_config(p)
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("run", help="run the staged pipeline (resumable)")
    _add_config(p)
    p.add_argument("--stages", default="all")
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--force", action="store_true")
    p.add_argument("--wait", action="store_true",
                   help="poll datasets_ready before starting")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("live", help="live external-camera inference")
    _add_config(p)
    p.add_argument("--source", default="0", help="camera index | file | rtsp://")
    p.add_argument("--engine", default=None)
    p.add_argument("--show", action="store_true")
    p.add_argument("--save", default=None)
    p.add_argument("--max-frames", type=int, default=None, dest="max_frames")
    p.add_argument("--pace", action="store_true",
                   help="play a video file at its own frame rate instead of flat out")
    p.set_defaults(func=cmd_live)

    p = sub.add_parser("export", help="export TensorRT FP16 engine (or ONNX fallback)")
    _add_config(p)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("bench", help="inference-only latency benchmark (Tier-5)")
    _add_config(p)
    p.add_argument("--engine", default=None)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--warmup", type=int, default=50)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("demo-clip", help="render the synthetic drone-flyover demo clip")
    p.add_argument("--out", default="samples/flyover.mp4")
    p.add_argument("--seconds", type=float, default=40.0)
    p.set_defaults(func=cmd_demo_clip)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
