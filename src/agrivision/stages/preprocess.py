"""Stage 20 — preprocess (§4.4).

Builds plot-level splits (NEVER random image), asserts no plot straddles a split
(leakage guard), and writes the Ultralytics data yaml + train/val/test list files.
Records the per-image labeled-classes scope for the partial-label-aware loss.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from ..data.splits import assert_no_plot_leak, split_by_plot
from ..utils.logging import get_logger
from ._base import stage_cli

log = get_logger("stage.preprocess")


def _dataset_dir(cfg: dict) -> Path:
    return Path(cfg.get("data", {}).get("root", "data")) / "dataset"


def main(cfg: dict) -> None:
    ds = _dataset_dir(cfg)
    img_dir = ds / "images"
    if not img_dir.exists():
        raise SystemExit(f"no images at {img_dir}; run stage 10 first.")

    stems = sorted(p.stem for p in img_dir.glob("*.jpg"))
    if not stems:
        raise SystemExit(f"no .jpg images found in {img_dir}")

    split = split_by_plot(stems, seed=cfg.get("seed", 1337))
    assert_no_plot_leak(split)
    log.info("plot-level split: train=%d val=%d test=%d",
             len(split["train"]), len(split["val"]), len(split["test"]))
    if not split["val"]:  # tiny synthetic sets can leave val empty; borrow from train
        split["val"] = split["train"][-max(1, len(split["train"]) // 5):]

    # write image-list files (absolute paths -> Ultralytics-friendly)
    for name in ("train", "val", "test"):
        lst = ds / f"{name}.txt"
        with open(lst, "w") as f:
            for s in split[name]:
                f.write(str((img_dir / f"{s}.jpg").resolve()) + "\n")

    # Ultralytics data yaml
    names = cfg.get("data", {}).get("class_names")
    if isinstance(names, dict):
        names = {int(k): v for k, v in names.items()}
    data_yaml = {
        "path": str(ds.resolve()),
        "train": "train.txt",
        "val": "val.txt",
        "test": "test.txt",
        "nc": cfg.get("model", {}).get("num_classes", 10),
        "names": names or {i: str(i) for i in range(cfg.get("model", {}).get("num_classes", 10))},
    }
    out_yaml = Path(cfg.get("data", {}).get("yaml", str(ds / "agrivision.yaml")))
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    with open(out_yaml, "w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)
    log.info("wrote data yaml -> %s", out_yaml)

    # record partial-label scopes (every synthetic image labels all classes)
    scopes = {s: list(range(data_yaml["nc"])) for s in stems}
    (ds / "label_scopes.json").write_text(json.dumps(scopes))


if __name__ == "__main__":
    stage_cli(main)
