"""Per-GPS-cell decision debounce (§2 changelog, §13).

Live decisions flicker frame-to-frame. We debounce per GPS cell: a cell's
candidate decision only 'sticks' after N consecutive agreeing frames. Actuation
is per-pass (the accumulated VRA map), never per-frame.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


@dataclass
class _CellState:
    last_spray: bool = False
    streak: int = 0
    stuck: bool = False          # has crossed the debounce threshold at least once
    votes_spray: int = 0
    votes_total: int = 0


class GPSCellDebouncer:
    def __init__(self, frames: int = 3, cell_m: float = 2.0):
        self.frames = max(1, int(frames))
        self.cell_m = float(cell_m)
        self._cells: dict[tuple[int, int], _CellState] = defaultdict(_CellState)

    def cell_of(self, gps_xy: tuple[float, float]) -> tuple[int, int]:
        return (int(gps_xy[0] // self.cell_m), int(gps_xy[1] // self.cell_m))

    def update(self, cell: tuple[int, int], spray: bool) -> bool:
        """Return the DEBOUNCED spray decision for this cell."""
        st = self._cells[cell]
        st.votes_total += 1
        st.votes_spray += int(spray)
        if spray == st.last_spray:
            st.streak += 1
        else:
            st.last_spray = spray
            st.streak = 1
        if st.streak >= self.frames:
            st.stuck = True
        # before the threshold is first crossed, stay DEFAULT-SAFE (no spray)
        return st.last_spray if st.stuck else False

    def vra_map(self) -> dict[tuple[int, int], bool]:
        """Per-pass Variable-Rate-Application map: cell -> spray (majority vote)."""
        out = {}
        for cell, st in self._cells.items():
            out[cell] = st.votes_total > 0 and (st.votes_spray * 2 > st.votes_total)
        return out
