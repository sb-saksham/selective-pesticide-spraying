"""Dose calculator (§3) — severity- and label-aware spray dose.

Dose scales with detection severity, bounded by per-class label-rate maxima
(the label-rate guard, §2.1). Conservative defaults; the real per-pesticide rates
come from the product label and regulatory limits (NOT fabricated here — they are
[VERIFY-AT-BUILD] and clamp the output).
"""
from __future__ import annotations

# PROVISIONAL per-class maximum application rate (ml/m^2). These are conservative
# placeholders that CLAMP the dose; replace with label-mandated rates before any
# field use. Marked provisional so they block production, not dev.
MAX_RATE_ML_PER_M2 = {
    0: 6.0,   # weed (herbicide)
    1: 5.0,   # leaf_blight (fungicide)
    2: 5.0,   # leaf_rust
    3: 5.0,   # powdery_mildew
    4: 4.0,   # aphid (insecticide)
    5: 4.0,   # caterpillar
    6: 5.0,   # bacterial_spot
    # 7,8,9 are non-pesticide -> handled by routing, never reach here
}

MIN_EFFECTIVE_ML_PER_M2 = 1.0


def dose_for(cls: int, severity: float, confidence: float) -> float:
    """Return ml/m^2, clamped to the provisional label maximum.

    Below a minimum effective dose we return 0 (don't waste/partially-treat).
    """
    cap = MAX_RATE_ML_PER_M2.get(int(cls))
    if cap is None:
        return 0.0
    sev = max(0.0, min(1.0, float(severity)))
    conf = max(0.0, min(1.0, float(confidence)))
    raw = cap * (0.4 + 0.6 * sev) * (0.5 + 0.5 * conf)
    dose = min(cap, raw)
    return dose if dose >= MIN_EFFECTIVE_ML_PER_M2 else 0.0
