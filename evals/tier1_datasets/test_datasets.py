"""Tier-1 — dataset benchmarks incl. cross-dataset (leakage-safe) (§4.4, §7).

The leakage-safety of the SPLIT is testable without the real datasets: a plot must
never straddle a split. The full cross-dataset accuracy benchmark requires the real
auth-gated datasets (Tier-8); we assert the requirement is recorded honestly.
"""
from __future__ import annotations


def test_split_is_plot_level_no_leak():
    from agrivision.data.splits import assert_no_plot_leak, split_by_plot

    stems = [f"plot{p:02d}_img{i:03d}" for p in range(10) for i in range(8)]
    split = split_by_plot(stems, seed=1337)
    # no plot in two splits
    assert_no_plot_leak(split)
    # deterministic
    assert split == split_by_plot(stems, seed=1337)
    # all images placed
    assert sum(len(v) for v in split.values()) == len(stems)


def test_random_image_split_would_leak_is_rejected():
    from agrivision.data.splits import assert_no_plot_leak

    # a deliberately leaky split (same plot in train and test) must raise
    leaky = {"train": ["plot01_imgA"], "val": [], "test": ["plot01_imgB"]}
    try:
        assert_no_plot_leak(leaky)
    except AssertionError:
        return
    raise AssertionError("leak guard failed to catch a straddling plot")


def test_checksum_mismatch_fails_loudly(tmp_path):
    from agrivision.data.download.registry import verify_checksum

    f = tmp_path / "blob.bin"
    f.write_bytes(b"hello")
    assert verify_checksum(f, "") is True            # no recorded sha -> presence-only
    assert verify_checksum(f, "deadbeef") is False    # wrong sha -> rejected
    assert verify_checksum(tmp_path / "missing", "x") is False


def test_auth_gated_sets_are_not_auto_downloaded():
    from agrivision.data.download.registry import REGISTRY

    gated = [s for s in REGISTRY.values() if s.auth_gated]
    assert gated, "expected at least one auth-gated dataset"
    for s in gated:
        assert s.manual_steps.strip(), f"{s.name} must document manual staging steps"
