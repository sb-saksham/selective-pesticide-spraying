"""Live external-camera inference (§6, stage 80).

Robust camera I/O: backend fallback (DSHOW/MSMF/V4L2) and RTSP auto-reconnect
with backoff. The loop REPORTS end-to-end FPS but does NOT gate on it (a webcam
caps ~30); the >=30 contract is the inference-only Tier-5 benchmark.
"""
from __future__ import annotations

import time

from ..agent import SprayAgent
from ..utils.logging import get_logger
from .overlay import FPSMeter, draw_overlay
from .preprocess import preprocess
from .trt_model import TRTModel

log = get_logger("infer.live")


def open_source(src: str):
    import cv2

    if src.isdigit():  # camera index — try OS-appropriate backends
        for backend in (cv2.CAP_V4L2, cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            try:
                cap = cv2.VideoCapture(int(src), backend)
            except Exception:
                continue
            if cap.isOpened():
                return cap
        raise RuntimeError(f"Could not open camera index {src}")
    cap = cv2.VideoCapture(src)  # file or rtsp://
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source {src}")
    return cap


def make_writer(save: str, cap):
    import cv2

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 640)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(save, fourcc, fps, (w, h))


def live(source: str, engine: str, cfg: dict, show: bool = True,
         save: str | None = None, max_frames: int | None = None,
         pace: bool = False) -> dict:
    import cv2

    model, agent = TRTModel(engine, cfg), SprayAgent(cfg)
    cap, fps = open_source(source), FPSMeter()
    is_stream = (not source.isdigit()) and "://" in source
    writer = make_writer(save, cap) if save else None
    misses = 0
    n = 0
    sprays = 0
    imgsz = cfg.get("model", {}).get("imgsz", 640)
    # --pace: play a file at its own frame rate (a camera already paces itself)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_dt = 1.0 / src_fps if (pace and src_fps > 0) else 0.0
    log.info("live source=%s backend=%s", source, model.backend)

    while True:
        t_frame = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            if is_stream and misses < cfg.get("live", {}).get("max_reconnect", 5):
                misses += 1
                time.sleep(min(2 ** misses, 30))  # backoff reconnect
                try:
                    cap = open_source(source)
                except Exception as e:  # noqa: BLE001
                    log.warning("reconnect attempt %d failed: %s", misses, e)
                continue
            break  # file ended, or stream gave up
        misses = 0

        pre = preprocess(frame, modalities={"rgb": frame}, imgsz=imgsz)
        # synthetic GPS cell from frame index so debounce is exercised offline
        t_inf = time.perf_counter()
        out = model(pre, gps_cell=(n // 30, 0))
        infer_ms = (time.perf_counter() - t_inf) * 1000
        decision = agent.decide_live(out)  # debounced per GPS cell; 'candidate'
        sprays += int(decision.spray)
        draw_overlay(frame, out, decision, fps.tick(), modalities_used=pre.modalities_used,
                     cfg=cfg, infer_ms=infer_ms)

        if writer:
            writer.write(frame)
        if show:
            cv2.imshow("AgriVision", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):  # Space pauses; any key resumes, Esc quits
                key = cv2.waitKey(0) & 0xFF
            if key == 27:  # Esc
                break
        if frame_dt:
            rest = frame_dt - (time.perf_counter() - t_frame)
            if rest > 0:
                time.sleep(rest)
        n += 1
        if max_frames is not None and n >= max_frames:
            break

    cap.release()
    if writer:
        writer.release()
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass

    # per-pass VRA map: the cells actuation would actually treat (majority vote)
    spray_cells = sorted(c[0] for c, s in agent.vra_map().items() if s)
    summary = {"frames": n, "spray_candidates": sprays, "backend": model.backend,
               "end_to_end_fps": round(fps._fps, 1), "vra_spray_cells": spray_cells}
    log.info("live summary: %s", summary)
    return summary
