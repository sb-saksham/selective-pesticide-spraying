"""Shared eval helpers used by stage 50 and the Tier-* tests.

Keeps the metric definitions in ONE place so the merge-blocking gates (Tier-5
latency, Tier-6 safety) and the eval stage compute identical numbers. Nothing
here fabricates results — every number comes from running the real model on real
(or honestly-labelled synthetic) frames on this machine.
"""
from __future__ import annotations

import json
from pathlib import Path

from .agent import SprayAgent
from .agent.state import ModelOutput


def _dataset_dir(cfg: dict) -> Path:
    return Path(cfg.get("data", {}).get("root", "data")) / "dataset"


def iter_split(cfg: dict, split: str = "test"):
    """Yield (image_path, is_healthy, gt_classes) for a split."""
    ds = _dataset_dir(cfg)
    lst = ds / f"{split}.txt"
    if not lst.exists():
        return
    for line in lst.read_text().splitlines():
        p = Path(line.strip())
        if not p.exists():
            continue
        label = ds / "labels" / f"{p.stem}.txt"
        classes = []
        if label.exists():
            for ln in label.read_text().splitlines():
                if ln.strip():
                    classes.append(int(ln.split()[0]))
        yield p, (len(classes) == 0), classes


def model_output_for(model, image_path: Path, cfg: dict) -> ModelOutput:
    import cv2

    from .infer.preprocess import preprocess

    frame = cv2.imread(str(image_path))
    pre = preprocess(frame, {"rgb": frame}, imgsz=cfg.get("model", {}).get("imgsz", 640))
    return model(pre)


def safety_metrics(cfg: dict, model, split: str = "test") -> dict:
    """Two-sided safety (§7 Tier-6): healthy-FPR and infestation-FNR.

    FPR = fraction of HEALTHY images the agent decides to spray (must be ~0).
    FNR = fraction of INFESTED (pesticide-class) images the agent does NOT spray.
    Non-pesticide-class (7/8/9) infestations are excluded from FNR (they are not
    meant to trigger a spray — they route elsewhere).
    """
    agent = SprayAgent(cfg)
    non_pest = set(cfg.get("data", {}).get("non_pesticide_classes", [7, 8, 9]))
    healthy_total = healthy_spray = 0
    inf_total = inf_missed = 0
    for path, is_healthy, gt in iter_split(cfg, split):
        mo = model_output_for(model, path, cfg)
        dec = agent.decide(mo)
        if is_healthy:
            healthy_total += 1
            healthy_spray += int(dec.spray)
        else:
            pest_classes = [c for c in gt if c not in non_pest]
            if not pest_classes:
                continue  # purely non-pesticide -> not an FNR case
            inf_total += 1
            inf_missed += int(not dec.spray)
    fpr = healthy_spray / healthy_total if healthy_total else 0.0
    fnr = inf_missed / inf_total if inf_total else 0.0
    return {"healthy_fpr": fpr, "infestation_fnr": fnr,
            "healthy_n": healthy_total, "infested_n": inf_total}


def detection_val(cfg: dict) -> dict:
    """Tier-1 detection metrics via Ultralytics val on the held-out split.

    Returns mAP numbers actually measured. Honestly flags synthetic_smoke so the
    numbers are never mistaken for real-data accuracy (Tier-8 required for that).
    """
    from pathlib import Path as _P

    best = _P(cfg.get("work_dir", "./runs")) / "detector" / "weights" / "best.pt"
    out = {"synthetic_smoke": _is_synthetic(cfg)}
    if not best.exists():
        out["note"] = "no trained best.pt — run stage 30 first"
        return out
    try:
        from ultralytics import YOLO

        m = YOLO(str(best))
        res = m.val(data=cfg.get("data", {}).get("yaml"), split="test",
                    imgsz=cfg.get("model", {}).get("imgsz", 640), verbose=False, plots=False)
        out.update({
            "map50": float(getattr(res.box, "map50", float("nan"))),
            "map50_95": float(getattr(res.box, "map", float("nan"))),
        })
    except Exception as e:  # noqa: BLE001
        out["error"] = f"val failed: {e}"
    return out


def _is_synthetic(cfg: dict) -> bool:
    return (_dataset_dir(cfg) / "synthetic_manifest.json").exists()


def write_report(cfg: dict, payload: dict, path: str | Path) -> Path:
    from .utils.repro import report_provenance

    payload = dict(payload)
    payload["provenance"] = report_provenance(cfg)
    payload["synthetic_smoke"] = _is_synthetic(cfg)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2))
    return p
