"""Live overlay (§6) — draws detections + the agent decision on a frame.

The decision is shown as 'candidate' in the live loop (actuation is per-pass).
Each box is labelled with its own action (SPRAY / REVIEW / FERTILIZE / ...) and a
boom strip at the bottom shows which nozzles the spray targets fall under, so the
demo says WHERE to act, not just whether. Modalities used and FPS are drawn so
the demo is self-documenting.
"""
from __future__ import annotations

_CLASS_NAMES = {
    0: "weed", 1: "blight", 2: "rust", 3: "mildew", 4: "aphid",
    5: "caterpillar", 6: "bact_spot", 7: "nutrient", 8: "water", 9: "mech",
}

# non-pesticide routes (§3) — mirrors safety_interlocks.check_all
_ROUTE_LABEL = {7: "FERTILIZE", 8: "IRRIGATE", 9: "FLAG"}

# BGR
_RED, _ORANGE, _YELLOW, _BLUE, _GREEN = (0, 0, 255), (0, 165, 255), (0, 220, 255), (255, 160, 0), (0, 200, 0)


def box_action(d, decision, cfg: dict, conf_scale: float = 1.0) -> tuple[str, tuple]:
    """Per-detection action label + colour, consistent with the agent's interlocks."""
    tau = cfg.get("deploy", {}).get("confidence_tau", 0.5)
    non_pest = set(cfg.get("data", {}).get("non_pesticide_classes", [7, 8, 9]))
    if d.cls in non_pest:
        return _ROUTE_LABEL.get(d.cls, "FLAG"), _BLUE
    if d.conf * conf_scale < tau:
        return "REVIEW", _ORANGE
    if decision.spray:
        return "SPRAY", _RED
    if decision.flagged_for_review:
        return "REVIEW", _ORANGE
    # eligible, but the per-GPS-cell debounce hasn't confirmed it yet
    return "CONFIRMING", _YELLOW


def nozzles_on(spray_boxes_x: list[tuple[float, float]], frame_w: int, n: int) -> list[int]:
    """Indices of boom nozzles whose lane overlaps any spray target (x1, x2)."""
    lane = frame_w / n
    return [i for i in range(n)
            if any(x1 < (i + 1) * lane and x2 > i * lane for x1, x2 in spray_boxes_x)]


def draw_overlay(frame, model_output, decision, fps: float, modalities_used=None,
                 cfg: dict | None = None, infer_ms: float | None = None):
    import cv2

    cfg = cfg or {}
    modalities_used = modalities_used or ["rgb"]
    fh, fw = frame.shape[:2]
    # detections are in the model's input space (imgsz x imgsz); map back to the frame
    sx = fw / max(1, model_output.img_w)
    sy = fh / max(1, model_output.img_h)

    spray_x: list[tuple[float, float]] = []
    for d in model_output.detections:
        action, color = box_action(d, decision, cfg, model_output.confidence_scale)
        x1, y1, x2, y2 = int(d.x1 * sx), int(d.y1 * sy), int(d.x2 * sx), int(d.y2 * sy)
        if action == "SPRAY":
            spray_x.append((x1, x2))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{action} {_CLASS_NAMES.get(d.cls, d.cls)} {d.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 30, y1 - 5)
        cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 4, ty + 3), (0, 0, 0), -1)
        cv2.putText(frame, label, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                    cv2.LINE_AA)

    n_noz = int(cfg.get("live", {}).get("boom_nozzles", 8))
    on = nozzles_on(spray_x, fw, n_noz)

    # decision banner — always say 'candidate' live (no per-frame actuation)
    if decision.spray:
        noz = ",".join(str(i + 1) for i in on) or "-"
        banner = (f"SPRAY {_CLASS_NAMES.get(decision.cls, decision.cls)} "
                  f"{decision.dose_ml_per_m2:.1f}ml/m2 | nozzles {noz} (candidate)")
        bcolor = _RED
    elif decision.reason == "spray_authorized":  # authorized, debounce not yet stuck
        n = cfg.get("live", {}).get("debounce_frames", 3)
        banner = f"CONFIRMING {_CLASS_NAMES.get(decision.cls, decision.cls)}: needs {n} agreeing frames"
        bcolor = _YELLOW
    elif decision.flagged_for_review:
        banner = f"FLAG/ABSTAIN: {decision.reason}"
        bcolor = _ORANGE
    elif decision.route in ("fertilizer", "irrigation", "flag"):
        banner = f"NO SPRAY -> {decision.route.upper()} ({decision.reason})"
        bcolor = _BLUE
    else:
        banner = f"NO SPRAY: {decision.reason}"
        bcolor = _GREEN
    cv2.rectangle(frame, (0, 0), (fw, 26), (0, 0, 0), -1)
    cv2.putText(frame, banner, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, bcolor, 1, cv2.LINE_AA)

    # spray boom: one lane per nozzle across the frame width, lit when targeted
    lane = fw / n_noz
    top, bot = fh - 52, fh - 30
    for i in range(n_noz):
        a, b = int(i * lane) + 2, int((i + 1) * lane) - 2
        lit = i in on
        cv2.rectangle(frame, (a, top), (b, bot), _RED if lit else (40, 40, 40), -1)
        cv2.rectangle(frame, (a, top), (b, bot), (255, 255, 255), 1)
        cv2.putText(frame, str(i + 1), ((a + b) // 2 - 4, bot - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)

    cell = getattr(model_output, "gps_cell", None)
    foot = (f"{fps:.1f} FPS (end-to-end)"
            + (f" | infer {infer_ms:.1f} ms" if infer_ms is not None else "")
            + f" | mods={'+'.join(modalities_used)}"
            + (f" | cell {cell[0]}" if cell else ""))
    cv2.rectangle(frame, (0, fh - 24), (fw, fh), (0, 0, 0), -1)
    cv2.putText(frame, foot, (6, fh - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


class FPSMeter:
    def __init__(self, smooth: float = 0.9):
        self._fps = 0.0
        self._last = None
        self.smooth = smooth

    def tick(self) -> float:
        import time

        now = time.perf_counter()
        if self._last is not None:
            dt = now - self._last
            if dt > 0:
                inst = 1.0 / dt
                self._fps = self.smooth * self._fps + (1 - self.smooth) * inst if self._fps else inst
        self._last = now
        return self._fps
