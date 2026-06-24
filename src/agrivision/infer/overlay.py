"""Live overlay (§6) — draws detections + the agent decision on a frame.

The decision is shown as 'candidate' in the live loop (actuation is per-pass).
Modalities used and FPS are drawn so the demo is self-documenting.
"""
from __future__ import annotations

_CLASS_NAMES = {
    0: "weed", 1: "blight", 2: "rust", 3: "mildew", 4: "aphid",
    5: "caterpillar", 6: "bact_spot", 7: "nutrient", 8: "water", 9: "mech",
}


def draw_overlay(frame, model_output, decision, fps: float, modalities_used=None):
    import cv2

    modalities_used = modalities_used or ["rgb"]
    for d in model_output.detections:
        color = (0, 0, 255) if decision.spray else (0, 200, 0)
        cv2.rectangle(frame, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), color, 2)
        label = f"{_CLASS_NAMES.get(d.cls, d.cls)} {d.conf:.2f}"
        cv2.putText(frame, label, (int(d.x1), max(12, int(d.y1) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # decision banner — always say 'CANDIDATE' live (no per-frame actuation)
    if decision.spray:
        banner = f"SPRAY CANDIDATE cls={decision.cls} dose={decision.dose_ml_per_m2:.1f}ml/m2"
        bcolor = (0, 0, 255)
    elif decision.flagged_for_review:
        banner = f"FLAG/ABSTAIN: {decision.reason}"
        bcolor = (0, 165, 255)
    else:
        banner = f"NO SPRAY: {decision.reason}"
        bcolor = (0, 200, 0)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(frame, banner, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, bcolor, 1, cv2.LINE_AA)

    foot = f"{fps:.1f} FPS (end-to-end) | mods={'+'.join(modalities_used)}"
    cv2.putText(frame, foot, (6, frame.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX,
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
