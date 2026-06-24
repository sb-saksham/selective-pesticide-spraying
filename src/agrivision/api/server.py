"""Optional ground-station API (§10) — ADVISORY ONLY, no actuator path (§13.4).

A thin FastAPI + WebSocket surface to stream candidate decisions to a ground
station for human review. It exposes NO endpoint that can actuate a sprayer; the
only write path in the system is the compliance log. Import is lazy so the base
install (without the [api] extra) never fails.
"""
from __future__ import annotations


def create_app(cfg: dict):
    from fastapi import FastAPI

    app = FastAPI(title="AgriVision Pro ground station (advisory)")

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "role": "advisory", "actuator": False}

    @app.get("/provenance")
    def provenance():
        from ..utils.repro import report_provenance

        return report_provenance(cfg)

    @app.get("/safety")
    def safety():
        s = cfg.get("safety", {})
        return {
            "fpr_ceiling_provisional": s.get("fpr_ceiling"),
            "fnr_ceiling_provisional": s.get("fnr_ceiling"),
            "note": "provisional ceilings block production, not dev; default-safe agent.",
        }

    return app
