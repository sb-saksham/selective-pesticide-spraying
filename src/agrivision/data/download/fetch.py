"""Idempotent, checksum-asserted download helper (§4.1).

Re-running skips completed files. Each fetch asserts an expected SHA and FAILS
LOUDLY on mismatch. We never invent URLs or checksums — callers pass the real
ones recorded at build time. Auth-gated sets do not use this path (they are
staged manually; see registry.print_manual_steps).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from ...utils.logging import get_logger

log = get_logger("data.fetch")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: str | Path, expected_sha256: str, *, timeout: int = 60) -> Path:
    """Download `url` to `dest`, verifying sha256. Idempotent + loud on mismatch."""
    import requests  # lazy

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        if _sha256(dest) == expected_sha256:
            log.info("skip (already present + checksum-valid): %s", dest.name)
            return dest
        log.warning("existing %s failed checksum; re-downloading", dest.name)
        dest.unlink()

    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("downloading %s -> %s", url, dest)
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)

    actual = _sha256(tmp)
    if actual != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"CHECKSUM MISMATCH for {url}\n  expected {expected_sha256}\n  got      {actual}\n"
            "Refusing to proceed with corrupt/unexpected data (§4.1).")
    tmp.rename(dest)
    log.info("ok: %s (sha256 verified)", dest.name)
    return dest
