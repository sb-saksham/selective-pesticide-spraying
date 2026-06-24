"""Dataset registry + checksum-validated readiness gate (§4.1, §4.2).

Auth-gated sets (IP102, Agriculture-Vision) are NOT auto-downloaded. The
downloader prints exact manual steps and expects the archive in
data/manual_stage/<dataset>/. Readiness = checksum-valid presence, not mere
existence.

Sizes/licenses are marked [VERIFY-AT-BUILD] — they must be confirmed from the
canonical source before any production claim. We never fabricate them.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from ...utils.logging import get_logger

log = get_logger("data.registry")


@dataclass
class DatasetSpec:
    name: str
    auth_gated: bool
    # exhaustively-labelled class ids for partial-label-aware merge (§4.3).
    # empty list => this source does not contribute detection labels.
    labels_classes: list[int]
    license: str = "[VERIFY-AT-BUILD]"
    approx_size_gb: str = "[VERIFY-AT-BUILD]"
    # manifest: relative_path -> sha256 (filled in at build time from the real
    # archive; empty => presence-only check until a checksum is recorded).
    manifest: dict[str, str] = field(default_factory=dict)
    manual_steps: str = ""


# The 10 problem classes are 0-9 (see config). Each source labels only a subset
# exhaustively; everything else must be IGNORED by the loss, not treated as
# background-negative (§4.3).
REGISTRY: dict[str, DatasetSpec] = {
    "plantvillage": DatasetSpec(
        name="plantvillage",
        auth_gated=False,
        labels_classes=[1, 2, 3, 6],  # leaf diseases (lab backgrounds — leakage risk, §4.4)
        license="[VERIFY-AT-BUILD: PlantVillage CC]",
        manual_steps="",
    ),
    "ip102": DatasetSpec(
        name="ip102",
        auth_gated=True,
        labels_classes=[4, 5],  # pests (long-tailed -> class-balanced sampling, §4.4)
        license="[VERIFY-AT-BUILD: IP102 research-use]",
        manual_steps=(
            "IP102 requires registration.\n"
            "  1. Request access at the IP102 project page.\n"
            "  2. Download the detection archive.\n"
            "  3. Place it at data/manual_stage/ip102/ (keep the archive name).\n"
            "  4. Re-run `agrivision run --wait` — the checksum gate will pick it up."
        ),
    ),
    "agriculture_vision": DatasetSpec(
        name="agriculture_vision",
        auth_gated=True,
        labels_classes=[0],  # weed/anomaly zones
        license="[VERIFY-AT-BUILD: Agriculture-Vision challenge terms]",
        manual_steps=(
            "Agriculture-Vision requires accepting the challenge terms.\n"
            "  1. Register and accept terms on the Agriculture-Vision site.\n"
            "  2. Download the dataset tarball.\n"
            "  3. Place it at data/manual_stage/agriculture_vision/.\n"
            "  4. Re-run `agrivision run --wait`."
        ),
    ),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksum(path: Path, expected_sha: str) -> bool:
    if not path.exists():
        return False
    if not expected_sha:  # no recorded checksum yet -> presence-only
        return True
    actual = _sha256(path)
    ok = actual == expected_sha
    if not ok:
        log.error("checksum MISMATCH for %s: expected %s got %s", path, expected_sha, actual)
    return ok


def _dataset_root(cfg: dict, spec: DatasetSpec) -> Path:
    if spec.auth_gated:
        base = Path(cfg.get("data", {}).get("manual_stage_dir", "data/manual_stage"))
    else:
        base = Path(cfg.get("data", {}).get("root", "data")) / "downloads"
    return base / spec.name


def expected_paths(cfg: dict) -> dict[str, Path]:
    """name -> the path whose checksum/presence proves readiness."""
    out: dict[str, Path] = {}
    for name, spec in REGISTRY.items():
        out[name] = _dataset_root(cfg, spec)
    return out


def datasets_ready(cfg: dict) -> bool:
    """Checksum-valid presence of every required dataset (§4.2).

    A dataset with a manifest must match every recorded sha. A dataset without a
    recorded manifest passes on directory presence (build-time todo: record the
    real checksums). Non-existent dirs are NOT ready.
    """
    paths = expected_paths(cfg)
    for name, root in paths.items():
        spec = REGISTRY[name]
        if not root.exists():
            log.info("dataset %s not present at %s", name, root)
            return False
        if spec.manifest:
            for rel, sha in spec.manifest.items():
                if not verify_checksum(root / rel, sha):
                    return False
    return True


def print_manual_steps(cfg: dict) -> None:
    for name, spec in REGISTRY.items():
        if spec.auth_gated and not _dataset_root(cfg, spec).exists():
            print(f"\n[MANUAL] {name} (auth-gated, license: {spec.license})")
            print(spec.manual_steps)
