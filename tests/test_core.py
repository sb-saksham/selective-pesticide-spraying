"""Core-logic unit tests (orchestration, agent, stores) — no GPU/model needed."""
from __future__ import annotations

import json


# --- OOM ladder ------------------------------------------------------------
def test_oom_rung_persistence(tmp_path):
    from agrivision.orchestration.oom import read_rung, write_rung

    cfg = {"work_dir": str(tmp_path)}
    assert read_rung(cfg) == 0
    write_rung(cfg, 2)
    assert read_rung(cfg) == 2


def test_apply_rung_writes_resolved_cfg_and_rung_unchanged(tmp_path):
    from agrivision.orchestration.oom import (
        FALLBACK_LADDER,
        apply_rung,
        rung_unchanged,
        write_rung,
    )

    cfg = {"work_dir": str(tmp_path), "train": {}, "model": {"imgsz": 640},
           "path": str(tmp_path / "cfg.yaml")}
    write_rung(cfg, 0)
    apply_rung(cfg, FALLBACK_LADDER[0])
    assert rung_unchanged(cfg) is True
    # advance the rung -> resolved cfg now mismatches -> resume must be refused
    write_rung(cfg, 1)
    assert rung_unchanged(cfg) is False


def test_fallback_ladder_descopes_monotonically():
    from agrivision.orchestration.oom import FALLBACK_LADDER

    batches = [r["batch"] for r in FALLBACK_LADDER]
    assert batches == sorted(batches, reverse=True)  # never increases
    assert FALLBACK_LADDER[-1]["imgsz"] <= FALLBACK_LADDER[0]["imgsz"]


# --- sentinels / DAG -------------------------------------------------------
def test_sentinels_roundtrip(tmp_path):
    from agrivision.orchestration import sentinels

    cfg = {"work_dir": str(tmp_path), "path": str(tmp_path / "c.yaml")}
    assert sentinels.done("10_data", cfg) is False
    sentinels.mark_done("10_data", cfg, extra={"k": 1})
    assert sentinels.done("10_data", cfg) is True
    payload = json.loads(sentinels.sentinel_path("10_data", cfg).read_text())
    assert payload["stage"] == "10_data" and "provenance" in payload


def test_stage_resolve_and_order():
    from agrivision.orchestration.sentinels import STAGE_ORDER, resolve

    assert resolve("all") == STAGE_ORDER
    assert resolve("train_detector") == ["30_train_detector"]
    # out-of-order request is reordered to DAG order
    assert resolve("50_eval,10_data") == ["10_data", "50_eval"]


def test_inputs_ready_gating(tmp_path):
    from agrivision.orchestration import sentinels

    cfg = {"work_dir": str(tmp_path), "path": "x"}
    assert sentinels.inputs_ready("10_data", cfg) is True  # no deps
    assert sentinels.inputs_ready("20_preprocess", cfg) is False
    sentinels.mark_done("10_data", cfg)
    assert sentinels.inputs_ready("20_preprocess", cfg) is True


# --- agent debounce --------------------------------------------------------
def test_debounce_is_default_safe_then_sticks():
    from agrivision.agent.debounce import GPSCellDebouncer

    d = GPSCellDebouncer(frames=3, cell_m=2.0)
    cell = (0, 0)
    # before threshold crossed -> default-safe (no spray) even if model says spray
    assert d.update(cell, True) is False
    assert d.update(cell, True) is False
    assert d.update(cell, True) is True  # 3rd consecutive -> sticks


def test_debounce_vra_majority_vote():
    from agrivision.agent.debounce import GPSCellDebouncer

    d = GPSCellDebouncer(frames=2)
    for _ in range(3):
        d.update((1, 1), True)
    d.update((1, 1), False)
    assert d.vra_map()[(1, 1)] is True  # 3 spray vs 1 no-spray


# --- dose calculator -------------------------------------------------------
def test_dose_clamped_to_label_max():
    from agrivision.agent.dose_calculator import MAX_RATE_ML_PER_M2, dose_for

    for cls in range(7):
        assert dose_for(cls, 1.0, 1.0) <= MAX_RATE_ML_PER_M2[cls]
    # non-pesticide class -> no dose
    assert dose_for(7, 1.0, 1.0) == 0.0


def test_dose_below_min_returns_zero():
    from agrivision.agent.dose_calculator import dose_for

    assert dose_for(4, 0.0, 0.0) == 0.0  # tiny severity/conf -> below min effective


# --- overlay: per-box action + nozzle targeting -----------------------------
def test_nozzles_on_maps_targets_to_lanes():
    from agrivision.infer.overlay import nozzles_on

    # 640px frame, 8 lanes of 80px: a box at x 170-230 sits in lane 2 only
    assert nozzles_on([(170, 230)], 640, 8) == [2]
    # straddling a lane boundary lights both lanes
    assert nozzles_on([(150, 170)], 640, 8) == [1, 2]
    assert nozzles_on([], 640, 8) == []


def test_box_action_matches_interlocks():
    from agrivision.agent.state import Decision
    from agrivision.infer.overlay import box_action
    from agrivision.models.heads.det import Detection

    cfg = {"deploy": {"confidence_tau": 0.25}, "data": {"non_pesticide_classes": [7, 8, 9]}}
    spray = Decision(spray=True, reason="spray_authorized")
    pending = Decision.no_spray(reason="spray_authorized")  # debounce not yet stuck

    def det(cls, conf):
        return Detection(cls, conf, 0, 0, 10, 10, 0.1)

    assert box_action(det(0, 0.9), spray, cfg)[0] == "SPRAY"
    assert box_action(det(0, 0.9), pending, cfg)[0] == "CONFIRMING"
    assert box_action(det(0, 0.1), spray, cfg)[0] == "REVIEW"      # below tau
    assert box_action(det(7, 0.9), spray, cfg)[0] == "FERTILIZE"   # never sprayed
    assert box_action(det(8, 0.9), spray, cfg)[0] == "IRRIGATE"


# --- temporal store --------------------------------------------------------
def test_temporal_store_roundtrip(tmp_path):
    from agrivision.temporal_store.store import Observation, TemporalStore

    s = TemporalStore(tmp_path / "t.sqlite")
    s.add(Observation(0, 0, 1, 0.8, 0.9, True, ts=1.0))
    s.add(Observation(0, 0, 1, 0.6, 0.9, True, ts=2.0))
    assert s.trend((0, 0)) == [0.8, 0.6]
    assert s.vra_map()[(0, 0)] is True
    gj = s.export_vra_geojson(tmp_path / "vra.geojson")
    assert json.loads(gj.read_text())["type"] == "FeatureCollection"
    s.close()


# --- config ----------------------------------------------------------------
def test_config_load_save_roundtrip(tmp_path):
    from agrivision.utils.config import load_config, save_config

    src = {"a": 1, "b": {"c": 2}, "path": "ignore-me"}
    p = tmp_path / "c.yaml"
    save_config(src, p)
    loaded = load_config(p)
    assert loaded["a"] == 1 and loaded["b"]["c"] == 2
    assert loaded["path"] == str(p.resolve())  # path is the self-reference, re-added


def test_provenance_block_has_required_keys():
    from agrivision.utils.repro import report_provenance

    prov = report_provenance({"x": 1})
    for k in ("git_sha", "config_hash", "lockfile_sha", "gpu", "cuda", "trt"):
        assert k in prov
