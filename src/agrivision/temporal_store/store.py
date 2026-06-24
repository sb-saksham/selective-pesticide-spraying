"""Georeferenced temporal store (§2.1 offline, Part 11).

Persists per-GPS-cell observations across passes/days so multi-day trend and
per-pass Variable-Rate-Application (VRA) maps can be built OFFLINE (never in the
live loop). Backed by stdlib sqlite so it has no heavy geo dependency; GeoPandas /
Rasterio / pykrige are optional extras used by the (offline) VRA interpolation.
"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Observation:
    cell_x: int
    cell_y: int
    cls: int | None
    severity: float
    confidence: float
    spray: bool
    ts: float


class TemporalStore:
    def __init__(self, path: str | Path = "runs/temporal_store.sqlite"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(self.path))
        self.con.execute(
            """CREATE TABLE IF NOT EXISTS obs (
                   cell_x INTEGER, cell_y INTEGER, cls INTEGER,
                   severity REAL, confidence REAL, spray INTEGER, ts REAL)""")
        self.con.commit()

    def add(self, obs: Observation) -> None:
        self.con.execute(
            "INSERT INTO obs VALUES (?,?,?,?,?,?,?)",
            (obs.cell_x, obs.cell_y, obs.cls, obs.severity, obs.confidence,
             int(obs.spray), obs.ts))
        self.con.commit()

    def from_decision(self, cell, decision) -> None:
        self.add(Observation(cell_x=cell[0], cell_y=cell[1], cls=decision.cls,
                             severity=decision.severity, confidence=decision.confidence,
                             spray=decision.spray, ts=time.time()))

    def vra_map(self) -> dict:
        """Aggregate latest-pass spray decision per cell -> VRA map (offline)."""
        rows = self.con.execute(
            """SELECT cell_x, cell_y, AVG(spray) FROM obs GROUP BY cell_x, cell_y""")
        return {(x, y): (avg > 0.5) for x, y, avg in rows}

    def trend(self, cell) -> list[float]:
        rows = self.con.execute(
            "SELECT severity FROM obs WHERE cell_x=? AND cell_y=? ORDER BY ts",
            (cell[0], cell[1]))
        return [r[0] for r in rows]

    def export_vra_geojson(self, path: str | Path, cell_m: float = 2.0) -> Path:
        """Write a minimal GeoJSON FeatureCollection of spray cells (offline)."""
        feats = []
        for (x, y), spray in self.vra_map().items():
            cx, cy = x * cell_m, y * cell_m
            feats.append({
                "type": "Feature",
                "properties": {"spray": bool(spray)},
                "geometry": {"type": "Point", "coordinates": [cx, cy]},
            })
        fc = {"type": "FeatureCollection", "features": feats}
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(fc, indent=2))
        return p

    def close(self) -> None:
        self.con.close()
