# AgriVision Pro — Precision Pesticide Intelligence System

**v3.1.0** · Codename `agrivision-pro` · sized for the **RTX 4070 Laptop (8GB VRAM)**, guaranteed realtime by an inference-only gate, default-safe (no spray), measured numbers only.

> **Status: field-trial preview — NOT production.** No "production"/pre-visual claim until Tier-8 real-data validation + regulatory sign-off (§13.6). Synthetic-smoke numbers are never accuracy evidence.

---

## What this is

A one-command, resumable pipeline that trains a multimodal crop-problem detector on 8GB, exports a TensorRT FP16 engine, gates it at **≥30 FPS inference-only**, enforces **two-sided safety** (don't spray healthy crops; don't miss real infestations), and runs a **live external-camera** demo.

- **10 problem classes (0–9)**; *healthy is derived* (no problem detection in a cell), never a YOLO class (§2.1).
- **Multimodality without big encoders** — RGB(+thermal)(+MS) enter through a learned fusion stem with modality dropout, so one weight set handles any subset incl. RGB-only webcam (§2.2).
- **Default-safe agent** — abstain on low confidence / OOD / missing modality; per-GPS-cell debounce; non-pesticide classes (7/8/9) route to fertilizer/irrigation/flag, never spray (§13).

## The contract (hard constraints)

| # | Constraint | Enforced by |
|---|---|---|
| C1 | Trains on 8GB VRAM / 16GB RAM without OOM | preflight + AMP + small batch + frozen stem + **subprocess OOM ladder** |
| C2 | **≥30 FPS inference-only** (TRT FP16, imgsz 640) | Tier-5 benchmark gate (not the live loop) |
| C3 | One command, resumable across days/reboots | `agrivision run` + stage sentinels + optional boot-resume unit |
| C4 | Live external-camera demo (webcam/USB/RTSP), RGB-only OK | `agrivision live` |
| C5 | Default-safe; two-sided safety; no fabricated metrics | agent interlocks + Tier-6 |
| C6 | Every reported number is measured on this laptop | provenance block in every report |

## Quickstart (uv)

```bash
# 1. install (CUDA torch from the cu130 index pinned in pyproject)
uv sync --extra dev

# 2. fast end-to-end smoke on SYNTHETIC data (proves the whole DAG runs)
uv run agrivision run --config configs/smoke.yaml --stages all

# 3. real run (after satisfying PREREQUISITES.md and setting prereqs_confirmed: true)
uv run agrivision preflight --config configs/laptop_4070.yaml
uv run agrivision run --config configs/laptop_4070.yaml --stages all --resume --wait

# 4. live external camera (RGB-only)
./agrivision live --source 0 --engine exports/agrivision_fp16.engine --show
```

### Demo: synthetic drone flyover

```bash
uv run agrivision demo-clip --out samples/flyover.mp4          # 40 s scripted field (synthetic)
uv run agrivision live --config configs/smoke.yaml \
    --source samples/flyover.mp4 --show --pace                 # Space = pause, Esc = quit
```

Each box carries its action (`SPRAY` / `CONFIRMING` / `REVIEW` / `FERTILIZE` / `IRRIGATE` /
`FLAG`) and the boom strip along the bottom lights the nozzles under every spray target. The run
ends by printing `vra_spray_cells` — the per-pass map a sprayer would actuate. Any
`--source` works the same way: a file, a camera index, or an `rtsp://` / `http://` stream.

## Stage DAG (§5.2)

```
00_preflight → 10_data → 20_preprocess → 30_train_detector → 40_train_aux
→ 50_eval → 60_export_trt → 70_validate_trt → 80_live_demo
```

Each stage runs in its own interpreter, writes a `.done` sentinel, and is skipped on resume. The detector stage is wrapped in the OOM fallback ladder (batch/imgsz/freeze descope, reboot-safe).

## Eval tiers (§7)

- **Tier-0** unit (shapes / losses / index math / partial-label masking)
- **Tier-1** dataset benchmarks incl. cross-dataset (leakage-safe)
- **Tier-2** synthetic smoke — *labelled "not proof"*
- **Tier-5** latency — inference-only ≥30 FPS — **HARD (C2)**
- **Tier-6** safety — healthy-FPR AND infestation-FNR (provisional ceilings) — **HARD (C5)**
- **Tier-7** ablation — RGB-only vs +thermal/+MS
- **Tier-8** real-data validation — required before any "production" claim

```bash
uv run pytest evals -q
```

## Honesty guardrails (§13)

Numbers not produced by a real run on this machine are marked `[TBD: from run <id>]`. Synthetic-smoke outputs carry `synthetic_smoke: true`. Provisional safety ceilings block production, not dev. Dataset sizes/licenses are `[VERIFY-AT-BUILD]` until confirmed from the canonical source. See [PREREQUISITES.md](PREREQUISITES.md).

## Layout

See [plan.md](plan.md) §11 for the full structure. Source lives under `src/agrivision/`.
