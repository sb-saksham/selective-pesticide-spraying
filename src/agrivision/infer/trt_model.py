"""Unified inference model (§2.1, §8, §10).

Backend priority: TensorRT FP16 .engine  ->  ONNX Runtime .onnx  ->  PyTorch .pt.
All three are loaded through Ultralytics, which performs NMS and returns decoded
boxes uniformly, so the rest of the stack is backend-agnostic. The chosen backend
is recorded honestly in `self.backend` and surfaced in provenance.

This is the object the live loop and the Tier-5 latency gate both call. It runs
the always-on detector every frame and the stress head every N frames (§2.1); the
seg head is toggleable.
"""
from __future__ import annotations

from pathlib import Path

from ..agent.state import ModelOutput
from ..models.heads.det import decode_ultralytics
from ..models.heads.seg import SegHead
from ..models.heads.stress import StressHead, ema
from ..utils.logging import get_logger

log = get_logger("infer.model")


def _pick_weights(engine: str | None, cfg: dict) -> tuple[str, str]:
    """Return (path, backend_label). Prefer engine, then onnx, then trained .pt."""
    candidates: list[tuple[str, str]] = []
    if engine:
        candidates.append((engine, "tensorrt"))
        candidates.append((str(Path(engine).with_suffix(".onnx")), "onnxruntime"))
    work = cfg.get("work_dir", "./runs")
    candidates.append((f"{work}/detector/weights/best.pt", "pytorch"))
    candidates.append((cfg.get("model", {}).get("detector", {}).get("weights", "yolov8s.pt"),
                       "pytorch-base"))
    for path, label in candidates:
        if path and Path(path).exists():
            return path, label
    # last resort: the configured base weights name (Ultralytics will fetch it)
    return cfg.get("model", {}).get("detector", {}).get("weights", "yolov8s.pt"), "pytorch-base"


class TRTModel:
    def __init__(self, engine: str | None = None, cfg: dict | None = None):
        self.cfg = cfg or {}
        path, backend = _pick_weights(engine, self.cfg)
        self.backend = backend
        self.weights_path = path
        if backend == "pytorch-base":
            log.warning("using BASE weights %s — NOT trained on the 10 problem "
                        "classes; outputs are not valid accuracy evidence.", path)
        from ultralytics import YOLO

        self.det = YOLO(path)
        self.imgsz = self.cfg.get("model", {}).get("imgsz", 640)
        # detector presence floor: surface candidate boxes BELOW the decision tau so
        # the agent can abstain+flag on borderline detections rather than miss them.
        self.conf = self.cfg.get("deploy", {}).get(
            "predict_conf", min(0.1, self.cfg.get("deploy", {}).get("confidence_tau", 0.25)))
        # class-agnostic NMS: one box per object, carrying its best class. Per-class NMS
        # keeps a box for every class hypothesis on the same blob, so a weak pesticide
        # guess under a confident non-pesticide one (e.g. nutrient) could trigger a spray.
        self.agnostic_nms = self.cfg.get("deploy", {}).get("agnostic_nms", True)
        self.stress_head = StressHead(self.cfg)
        self.seg_head = SegHead(self.cfg)
        self.stress_every_n = self.cfg.get("model", {}).get("heads", {}).get("stress_every_n", 3)
        self._frame = 0
        self._stress_ema: float | None = None

    def __call__(self, pre, gps_cell=None) -> ModelOutput:
        """pre: Preprocessed (or anything with .rgb/.imgsz/.modalities_used)."""
        rgb = pre.rgb
        h, w = rgb.shape[:2]
        res = self.det.predict(rgb, imgsz=self.imgsz, conf=self.conf,
                               agnostic_nms=self.agnostic_nms, verbose=False)[0]
        dets = decode_ultralytics(res, w, h)

        stress = None
        if self._frame % max(1, self.stress_every_n) == 0:
            sr = self.stress_head.score(rgb, getattr(pre, "modalities_used", ["rgb"]))
            sr.score = ema(self._stress_ema, sr.score)
            self._stress_ema = sr.score
            stress = sr
        seg = self.seg_head.infer(rgb) if self.seg_head.enabled else None
        self._frame += 1

        # Confidence attenuation applies only when a modality the model EXPECTS is
        # absent (§3). An RGB-native detector treats RGB-only as its FULL set, so it
        # is NOT attenuated. Attenuation activates for a multimodal-trained model
        # (model.expects_modalities) when thermal/MS are missing.
        used = list(getattr(pre, "modalities_used", ["rgb"]))
        expects = self.cfg.get("model", {}).get("expects_modalities", ["rgb"])
        missing = [m for m in expects if m not in used]
        conf_scale = 1.0
        if missing:
            atten = self.cfg.get("safety", {}).get("ood_attenuation", 0.5)
            # one step of attenuation per missing expected modality, floored
            conf_scale = max(0.3, 1.0 - atten * (len(missing) / max(1, len(expects))))

        return ModelOutput(detections=dets, img_w=w, img_h=h, stress=stress, seg=seg,
                           modalities_used=list(getattr(pre, "modalities_used", ["rgb"])),
                           confidence_scale=conf_scale, gps_cell=gps_cell)
