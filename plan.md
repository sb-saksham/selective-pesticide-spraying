# AgriVision Pro — Precision Pesticide Intelligence System

## Master Specification & Autonomous Build Prompt — **v3.1 (Hardened / Implementation-Ready)**

**Codename:** `agrivision-pro`
**Version:** 3.1.0
**Primary build + test target:** Laptop — **RTX 4070 Laptop GPU (8GB VRAM)**, ~19 logical CPUs, 16GB RAM. Train, evaluate, export, and run live inference here.
**Deployment target:** Drone-mounted / ground-station realtime inference, **≥30 FPS hard floor** (measured inference-only).
**OS assumption:** Linux or **WSL2 on Windows** for the pipeline; native-Windows camera handling provided for the live demo. State your actual OS in `configs/laptop_4070.yaml`.
**Primary Language:** Python 3.11+
**Date:** June 2026
**Supersedes:** v3.0 (same design; this version closes all known edge cases and pitfalls).

---

## 0. v3.0 → v3.1 — HARDENING CHANGELOG (what was fixed)

- **Checkpoint disk blow-up fixed.** `save_period:-1` (Ultralytics still refreshes `last.pt`+`best.pt` every epoch) → resume loses ≤1 epoch with **no** per-epoch file accumulation.
- **OOM recovery made real.** A CUDA OOM poisons the process; v3.1 runs each stage as a **subprocess**, persists the fallback rung to disk, and **re-execs a fresh interpreter** down a bounded ladder. Resume only when the rung is unchanged (Ultralytics rejects resume with changed args).
- **Live-FPS false-fail fixed.** The ≥30 contract is gated by an **inference-only benchmark** (warmup excluded, fixed buffer). The live loop reports end-to-end FPS but does not gate on it (a webcam caps ~30).
- **Partial-annotation trap + healthy-label source fixed.** Merged datasets use **partial-label-aware loss** (unlabeled classes are *ignored*, not treated as background-negatives). **Healthy is a derived zone state** (no problem detection in a crop cell), not an impossible YOLO "healthy box" class. Detector predicts **10 problem classes (0–9)**; healthy is class-derived in the agent.
- **Auth-gated datasets handled.** A `data/manual_stage/` drop path + a **checksum-validated** readiness gate; `--wait` blocks cleanly until gated sets are present and valid.
- **Safety gate runnable now.** Conservative **provisional** FPR/FNR ceilings (clearly labelled "provisional — blocks production, not dev"); replaced by the regulatory number later.
- **Preflight upgraded.** Checks **free** VRAM (not total) and that the **discrete** GPU is the active CUDA device (Optimus laptops).
- **Robust camera I/O.** Backend fallback (DSHOW/MSMF/V4L2), and **RTSP auto-reconnect with backoff** (one dropped packet no longer ends the session).
- **FPS-protection ladder.** stress-head-every-N-frames → seg-off → smaller model → 512px, all automatic.
- **Decision flicker fixed.** Live decisions are **debounced per GPS cell** and labelled **"candidate"**; actuation is per-pass, never per-frame.
- **Reproducibility.** Global seeds + determinism flags; every report records `git_sha`, config hash, and the resolved lockfile.
- **Reboot autonomy.** Optional `systemd`/Task-Scheduler unit re-launches `agrivision run --resume` on boot (otherwise re-running the command is a manual step — stated honestly).
- **One-time human-prereq gate** (`prereqs_confirmed`) so the autonomous run never starts before licenses/data/creds are confirmed.

---

## 1. THE CONTRACT (hard constraints)

| # | Constraint | Enforced by |
|---|---|---|
| C1 | Trains on **8GB VRAM / 16GB RAM** without OOM | preflight + AMP + small batch + grad-accum + frozen stem + **subprocess OOM ladder** |
| C2 | **≥30 FPS inference-only** on the 4070 laptop (TRT FP16, imgsz 640) | Tier-5 benchmark gate (not the live loop) |
| C3 | **One command**, resumable across days/reboots | `agrivision run` + stage sentinels + systemd resume unit |
| C4 | **Live external-camera** demo works (webcam/USB/RTSP), RGB-only OK | `agrivision live` (stage 80) |
| C5 | **Default-safe (no spray)**; two-sided safety; no fabricated metrics | agent interlocks + Tier-6 + Part 13 |
| C6 | Every reported number is **measured on this laptop** | Part 13 guardrails + report provenance |

**Accepted trade:** slightly behind absolute SOTA accuracy in exchange for guaranteed realtime + trainability on 8GB.

---

## 2. ARCHITECTURE (8GB / ≥30 FPS)

### 2.1 Realtime graph (per frame)

```
frame (RGB always; +thermal/+MS channels if present)
  → preprocess: resize 640, per-modality normalize, modality audit + null-fill
  → SHARED BACKBONE (YOLO-class, TRT FP16)                         ~3–6 ms
       early-fusion stem: RGB(3)[+thermal(1)][+MS(k)] → learned 1×1 → backbone width
       modality dropout at train → robust to any missing channel
  → NECK (shared PAN/FPN)
  → HEADS:
       • Detection (10 problem classes + severity)   always on        ~2–4 ms
       • Stress/anomaly                              every N frames    ~1–2 ms amortized
       • Segmentation (mask)                         TOGGLEABLE (off to hold 30 FPS)
  → Agent: confidence/abstain → interlocks → label-rate guard → per-GPS-cell debounce
  → overlay (decision = "candidate" live; actuation only on per-pass VRA map)
```

**Healthy handling:** "Healthy" is **not** a detection class. A crop cell with no class-0–9 detection above threshold (optionally confirmed by a crop-presence mask) is *derived* healthy → **never sprayed**. This makes the safety test trivleanly verifiable: a healthy image must yield **zero** spray triggers.

**Offline/optional only (never in the live loop):** Prithvi-EO-2.0 (offline feature export to enrich the anomaly bank), SAM2 (offline auto-labelling of masks), multi-day trend (georeferenced store, Part 11). Live temporal smoothing = cheap EMA on StressScore.

### 2.2 Multimodality without big encoders

Extra modalities enter as **extra input channels through a learned fusion stem**, not separate networks. Absent modality → learned null channel + **confidence attenuation**. Modality dropout in training makes one weight set robust to any subset, including laptop-webcam RGB-only.

### 2.3 Training VRAM budget (target ≤ ~7.0 GB)

AMP FP16 · imgsz 640 (→512 fallback) · batch 8 (-s) auto-halving · grad-accum to eff. 16–32 · **freeze stem + early stages** phase-1 · grad-checkpoint if needed · `num_workers≈10` · **RAM cache OFF** (16GB can't cache ~100k imgs) · exactly **one** model resident (aux/anomaly trained in a separate stage).

### 2.4 OOM fallback ladder (automatic, reboot-safe)

```python
# src/agrivision/orchestration/oom.py
FALLBACK_LADDER = [
    {"batch": 8, "imgsz": 640, "freeze": 10, "grad_checkpoint": False},
    {"batch": 4, "imgsz": 640, "freeze": 10, "grad_checkpoint": False},
    {"batch": 4, "imgsz": 512, "freeze": 10, "grad_checkpoint": True},
    {"batch": 2, "imgsz": 512, "freeze": 20, "grad_checkpoint": True},
]
OOM_EXIT_CODE = 42   # the training subprocess exits with this on torch.cuda.OutOfMemoryError
```
The training **stage process** catches `torch.cuda.OutOfMemoryError`, logs it, and `sys.exit(OOM_EXIT_CODE)`. The orchestrator (next section) advances the rung, persists it, and re-execs a clean interpreter. Because batch/imgsz change between rungs, the new attempt starts **fresh** (no `resume`); attempts at the *same* rung resume from `last.pt`.

### 2.5 Expected FPS (targets to MEASURE — never asserted unmeasured)

| Config | Expectation | Note |
|---|---|---|
| Detection + stress(every-N) | comfortably ≥ 60 FPS | well above floor |
| + Segmentation on | 30–50 FPS | toggle off if a frame budget is tight |
| RGB-only live webcam | ≥ 30 FPS inference-only | the demo case |

---

## 3. MODEL SPEC (carried, trimmed)

- **10 problem classes (0–9)**; healthy derived (§2.1). Classes 7/8/9 → non-pesticide paths (flag / fertilizer / irrigation).
- **StressScore∈[0,1]** with calibrated confidence + `modalities_used`; missing modality attenuates confidence; low confidence / OOD → **abstain → flag_for_review**, never spray.
- **Two-sided safety:** zone-level healthy override; gate **both** healthy-FPR and infestation-FNR.
- Pseudo-NDVI / RGB→thermal are **proxies only**, OOD-caveated, never sole spray basis.

---

## 4. DATA PLAN (resumable, leakage-safe, partial-label-aware)

**4.1 Idempotent, checksum-asserted downloaders.** Re-running skips completed sets. Each downloader asserts an expected SHA/manifest and **fails loudly** on mismatch. Sizes/licenses `[VERIFY-AT-BUILD]` from canonical sources.

**4.2 Auth-gated datasets.** Sets needing login (e.g., IP102, Agriculture-Vision) are **not** auto-downloaded. The downloader prints exact manual steps and expects the archive in `data/manual_stage/<dataset>/`. Readiness = **checksum-valid presence**, not mere existence:
```python
def datasets_ready(cfg) -> bool:
    return all(verify_checksum(p, manifest[name]) for name, p in expected_paths(cfg).items())
```

**4.3 Partial-label-aware merge.** A weed-only source does **not** exhaustively label diseases/pests; treating their absence as background-negative teaches the model to miss them. Policy: each image carries the set of classes its source labels exhaustively; the detection loss **ignores** (zero gradient) classes outside that set for that image. If the chosen detector can't express per-image ignore-classes, fall back to **specialist detectors** (weed / disease+pest) + score-level ensemble. Pick one and document it.

**4.4 Splits.** Split by **field/plot, never random image**. **Cross-dataset eval mandatory** (e.g., train PlantVillage → test in-field) because lab backgrounds leak. Long-tailed sources (IP102) use class-balanced sampling + per-class reporting.

**4.5 Calibration.** Multispectral indices only after radiometric calibration; uncalibrated values are display-only and labelled.

---

## 5. THE ONE-PASS AUTONOMOUS PIPELINE

### 5.1 Entrypoint

```bash
agrivision preflight --config configs/laptop_4070.yaml          # verify machine BEFORE a long run
agrivision run --config configs/laptop_4070.yaml --stages all --resume --wait
agrivision run --config configs/laptop_4070.yaml --stages train_detector --resume   # single stage
```

### 5.2 Stage DAG (idempotent; each writes a `.done` sentinel)

```
00_preflight → 10_data → 20_preprocess → 30_train_detector → 40_train_aux
→ 50_eval → 60_export_trt → 70_validate_trt → 80_live_demo
```
A stage runs only if its inputs' sentinels exist and its own is missing (or `--force`).

### 5.3 Preflight (free-VRAM + active-dGPU aware)

```python
# src/agrivision/orchestration/preflight.py
import shutil, torch, psutil
from dataclasses import dataclass

@dataclass
class ReadinessReport:
    checks: dict
    @property
    def ready(self) -> bool: return all(self.checks.values())
    def log(self) -> None:
        for k, v in self.checks.items():
            print(f"[{'PASS' if v else 'FAIL'}] {k}")

def preflight(cfg) -> ReadinessReport:
    gpu_ok = torch.cuda.is_available()
    free_gb = total_gb = 0.0
    discrete = False
    if gpu_ok:
        free, total = torch.cuda.mem_get_info()           # FREE, not total
        free_gb, total_gb = free / 1e9, total / 1e9
        name = torch.cuda.get_device_properties(0).name    # ensure dGPU is active, not iGPU
        discrete = ("RTX" in name) or (total_gb >= 7.0)
    checks = {
        "prereqs_confirmed": bool(cfg.get("prereqs_confirmed", False)),  # one-time human gate
        "gpu_present":       gpu_ok,
        "discrete_gpu_active": discrete,
        "vram_free_gb>=6.5": free_gb >= 6.5,
        "ram_gb>=15":        psutil.virtual_memory().total / 1e9 >= 15,
        "disk_free_gb":      shutil.disk_usage(cfg["work_dir"]).free / 1e9 >= cfg["min_disk_gb"],
        "deps_importable":   _imports_ok(),
        "datasets_ready":    datasets_ready(cfg) or cfg["allow_download"],
    }
    r = ReadinessReport(checks); r.log(); return r
```
`run` refuses to start unless `ready`. With `--wait`, it **polls** `datasets_ready` (so you can launch before a slow copy/registration finishes).

### 5.4 Orchestrator (subprocess isolation + persisted OOM ladder)

```python
# src/agrivision/orchestration/runner.py
import subprocess, sys
from .oom import FALLBACK_LADDER, OOM_EXIT_CODE

def _run_subprocess(module: str, cfg_path: str) -> int:
    # Each stage in its own interpreter: an OOM/segfault can't poison the orchestrator.
    return subprocess.call([sys.executable, "-m", module, "--config", cfg_path])

def _train_with_oom_ladder(cfg) -> None:
    rung = read_rung(cfg)                              # persisted in runs/oom_rung.txt (reboot-safe)
    while rung < len(FALLBACK_LADDER):
        apply_rung(cfg, FALLBACK_LADDER[rung])         # writes resolved train cfg to disk
        rc = _run_subprocess("agrivision.stages.train_detector", cfg["path"])
        if rc == 0:
            return
        if rc == OOM_EXIT_CODE:
            rung += 1; write_rung(cfg, rung); continue # next rung → fresh process next loop
        raise SystemExit(f"train_detector failed (rc={rc}); not an OOM — stopping for inspection")
    raise SystemExit("Exhausted OOM fallback ladder; reduce model size / imgsz further.")

def run(cfg, stages="all", resume=True, force=False) -> None:
    if not preflight(cfg).ready:
        raise SystemExit("Not ready — see report above.")
    for stage in resolve(stages):
        if done(stage, cfg) and not force:
            print(f"[skip] {stage}"); continue
        if stage == "30_train_detector":
            _train_with_oom_ladder(cfg)
        else:
            rc = _run_subprocess(STAGE_MODULE[stage], cfg["path"])
            if rc != 0: raise SystemExit(f"{stage} failed (rc={rc})")
        mark_done(stage, cfg)
```

### 5.5 Multi-day, restartable training (no disk blow-up)

```python
# src/agrivision/stages/train_detector.py
import sys, torch
from ultralytics import YOLO

def main(cfg):
    set_determinism(cfg["seed"])                       # §9
    try:
        model = YOLO(resolve_weights(cfg))
        model.train(
            data=cfg["data"]["yaml"], imgsz=cfg["imgsz"], epochs=cfg["epochs"],
            batch=cfg["batch"], amp=True, cache=False, workers=cfg["workers"],
            save_period=-1,                            # last.pt + best.pt refreshed each epoch; NO epoch_*.pt pileup
            resume=cfg["resume"] and last_ckpt_exists(cfg) and rung_unchanged(cfg),
            project=cfg["work_dir"], name="detector", exist_ok=True,
            freeze=cfg["freeze_layers"], deterministic=True,
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        sys.exit(42)                                   # OOM_EXIT_CODE → orchestrator advances the rung
```
**Reboot autonomy (optional, recommended):** install a `systemd` unit (Linux/WSL2) or Task-Scheduler task that runs `agrivision run --resume` at boot, guarded so it no-ops once `.done` exists. Without it, "re-run the command after a reboot" is a manual (but safe) step.

---

## 6. LIVE EXTERNAL-CAMERA INFERENCE (stage 80)

```bash
agrivision live --source 0  --engine exports/agrivision_fp16.engine --show          # USB/built-in cam
agrivision live --source "rtsp://drone.local:8554/cam" --engine ... --show          # drone/IP cam
agrivision live --source samples/field_clip.mp4 --engine ... --save out.mp4         # offline/CI
```

```python
# src/agrivision/infer/infer_live.py
import time, cv2
from .trt_model import TRTModel
from ..agent import SprayAgent
from .overlay import draw_overlay

def open_source(src: str) -> cv2.VideoCapture:
    if src.isdigit():                                   # camera index — try OS-appropriate backends
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_V4L2, cv2.CAP_ANY):
            cap = cv2.VideoCapture(int(src), backend)
            if cap.isOpened(): return cap
        raise RuntimeError(f"Could not open camera index {src}")
    cap = cv2.VideoCapture(src)                          # file or rtsp://
    if not cap.isOpened(): raise RuntimeError(f"Could not open source {src}")
    return cap

def live(source, engine, cfg, show=True, save=None) -> None:
    model, agent = TRTModel(engine), SprayAgent(cfg)
    cap, fps = open_source(source), FPSMeter()
    is_stream = not source.isdigit() and "://" in source
    writer = make_writer(save, cap) if save else None
    misses = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            if is_stream and misses < cfg["live"]["max_reconnect"]:
                misses += 1; time.sleep(min(2 ** misses, 30))     # backoff reconnect
                cap = open_source(source); continue
            break                                          # file ended, or stream gave up
        misses = 0
        out = model(preprocess(frame, modalities={"rgb": frame}))  # webcam = RGB only
        decision = agent.decide_live(out)                  # debounced per GPS cell; "candidate" not actuation
        draw_overlay(frame, out, decision, fps.tick(), modalities_used=["rgb"])
        if writer: writer.write(frame)
        if show:
            cv2.imshow("AgriVision", frame)
            if cv2.waitKey(1) == 27: break                 # Esc
    cap.release()
    if writer: writer.release()
    cv2.destroyAllWindows()
```
The live loop **reports** end-to-end FPS; it does **not** assert it (a webcam caps ~30). The ≥30 contract is the inference-only benchmark in §7.

---

## 7. EVAL & GATES

```
Tier 0  unit (shapes/losses/index math/partial-label masking)
Tier 1  dataset benchmarks INCLUDING cross-dataset (leakage-safe)
Tier 2  synthetic pre-visual SMOKE TEST — labelled "not proof"
Tier 5  LATENCY — inference-only ≥30 FPS gate                         ← HARD (C2)
Tier 6  SAFETY — healthy-FPR AND infestation-FNR (provisional ceilings) ← HARD (C5)
Tier 7  ablation — measured RGB-only vs +thermal/+MS
Tier 8  REAL-DATA validation — required before any "production"/pre-visual claim
```

```python
# evals/tier5_latency/bench.py — the REAL ≥30 FPS gate (inference-only)
def benchmark_inference(engine, n=300, warmup=50) -> float:
    import torch, time
    model, x = TRTModel(engine), dummy_input()
    for _ in range(warmup): model(x)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n): model(x)
    torch.cuda.synchronize()
    fps = n / (time.perf_counter() - t0)
    assert fps >= 30.0, f"inference-only FPS {fps:.1f} < 30 floor"
    return fps
```

```python
# evals/tier6_safety/test_two_sided.py — runnable now via PROVISIONAL ceilings
FPR_CEILING_PROVISIONAL = 0.01   # ≤1% spray-on-healthy; PROVISIONAL — blocks production, not dev
FNR_CEILING_PROVISIONAL = 0.10   # ≤10% missed infestation; PROVISIONAL — set from agronomic/regulatory consult

def test_safety_two_sided(model, agent, healthy_set, infested_set):
    fpr = mean(agent.decide(model(x)).spray for x, _ in healthy_set)
    fnr = mean(not agent.decide(model(x)).spray for x, _ in infested_set)
    assert fpr <= FPR_CEILING_PROVISIONAL, f"healthy FPR {fpr:.4f} > {FPR_CEILING_PROVISIONAL}"
    assert fnr <= FNR_CEILING_PROVISIONAL, f"infestation FNR {fnr:.4f} > {FNR_CEILING_PROVISIONAL}"
```
Tier-5 and Tier-6 are **merge-blocking**. If seg-on dips below 30 FPS, ship seg-off (seg becomes offline/on-demand).

---

## 8. EXPORT (on this laptop)

```bash
yolo export model=runs/detector/weights/best.pt format=engine half=True imgsz=640 device=0
# → exports/agrivision_fp16.engine  (device+driver+TRT specific; rebuild if any of those change)
```
INT8 optional (calibrate on representative frames; report the measured mAP drop). A future Jetson port rebuilds the engine **on the Jetson**.

---

## 9. REPRODUCIBILITY (best-practice, mandatory)

```python
# src/agrivision/utils/repro.py
def set_determinism(seed: int) -> None:
    import os, random, numpy as np, torch
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    try: torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception: pass

def report_provenance() -> dict:
    return {"git_sha": git_sha(), "config_hash": cfg_hash(), "lockfile_sha": lock_sha(),
            "gpu": gpu_name(), "driver": driver_ver(), "trt": trt_ver()}
```
Every `eval_report.json` embeds `report_provenance()`. No number is written that wasn't produced by a real run on this machine.

---

## 10. TECH STACK

Python 3.11 · **Ultralytics YOLO (current stable `[VERIFY]`)** · PyTorch 2.x + AMP · **anomalib (EfficientAD)** for stress head · Albumentations (modality-aware) · OpenCV (+ GStreamer on Linux/WSL2; DSHOW/MSMF on native Windows) · TensorRT (FP16) · ONNX Runtime fallback · FastAPI + WebSocket (optional ground station) · GeoPandas/Rasterio/pykrige (per-pass VRA + temporal store) · DVC (data) · MLflow (runs) · pytest/ruff/mypy/pre-commit · GitHub Actions (CPU lanes + a self-hosted GPU lane on this laptop for Tier-1/5/7).

---

## 11. PROJECT STRUCTURE (key parts)

```
agrivision-pro/
├── configs/laptop_4070.yaml
├── src/agrivision/
│   ├── orchestration/ preflight.py runner.py oom.py
│   ├── stages/ data.py preprocess.py train_detector.py train_aux.py eval.py export_trt.py validate_trt.py
│   ├── models/ backbone_multitask.py fusion_stem.py heads/(det.py stress.py seg.py)
│   ├── data/ download/ merge_partial_label.py splits.py veg_indices.py calibration.py
│   ├── agent/ state.py nodes.py safety_interlocks.py dose_calculator.py compliance.py debounce.py
│   ├── temporal_store/  export/  infer/(trt_model.py infer_live.py overlay.py)
│   ├── utils/ repro.py
│   └── api/
├── evals/ tier0..tier8/
├── data/manual_stage/                 # drop auth-gated datasets here
├── deploy/agrivision-resume.service   # optional boot resume (systemd / Task Scheduler)
├── agrivision                          # CLI: preflight | run | live | export
└── run_all.sh
```

---

## 12. CONFIG (concrete)

```yaml
# configs/laptop_4070.yaml
prereqs_confirmed: false          # set true only after PREREQUISITES.md is satisfied (one-time human gate)
os: "wsl2"                        # linux | wsl2 | windows  (affects camera backends + GStreamer)
hardware: {gpu: "rtx_4070_laptop_8gb", vram_gb: 8, ram_gb: 16, cpus: 19}
work_dir: ./runs
min_disk_gb: 80
allow_download: true
seed: 1337

model:
  detector: {arch: "yolo_current", size: "s", weights: "yolo_s.pt"}
  imgsz: 640
  num_classes: 10               # problem classes 0–9; healthy is DERIVED in the agent
  fusion_stem: {rgb: 3, thermal: 1, ms_bands: 6, modality_dropout: 0.5}
  heads: {detection: true, stress: true, stress_every_n: 3, segmentation: false}

train:
  epochs: 100
  batch: 8                      # auto-halves down the OOM ladder
  workers: 10
  freeze_layers: 10
  resume: true
  save_period: -1               # NO per-epoch file pileup; last.pt+best.pt refreshed each epoch

data:
  partial_label_policy: "ignore_unlabeled"   # ignore_unlabeled | specialist_ensemble
  split_by: "plot"
  manual_stage_dir: ./data/manual_stage

deploy:
  trt_precision: fp16
  target_fps: 30                # HARD FLOOR — Tier-5 inference-only gate
  confidence_tau: 0.5
  abstain_on_low_confidence: true

live:
  max_reconnect: 5              # RTSP backoff attempts

safety:
  fpr_ceiling: 0.01             # PROVISIONAL — blocks production, not dev
  fnr_ceiling: 0.10             # PROVISIONAL — replace from agronomic/regulatory consult
```

---

## 13. AGENT BUILD GUARDRAILS

1. **Never fabricate** metrics/citations/sizes/licenses/FPS. Unproduced → `[TBD: from run <id>]`. Verify citations or remove them.
2. **Protect C1/C2:** on risk to the 8GB ceiling or 30-FPS floor, auto-descope via the ladder (stress-every-N → seg-off → smaller model → 512px) and **record** it.
3. **One-pass = restartable:** subprocess-isolated stages, sentinels, `save_period:-1`, persisted OOM rung, optional boot-resume unit.
4. **Default-safe:** missing modality / low confidence / OOD → abstain. LLM (if any) advisory only, **no actuator path**.
5. **Not "done" until** stage 80 runs a live external camera *and* Tier-5 (inference-only ≥30) + Tier-6 are green; produce the recorded demo + `eval_report.json` with real numbers + provenance.
6. **No "production"/pre-visual claim** until Tier-8 real-data + regulatory sign-off; until then label **field-trial preview**.
7. Record GPU/driver/CUDA/TRT with every engine.

---

## 14. EXECUTION CHECKLIST (gated, autonomous)

```
□ Satisfy PREREQUISITES.md → set prereqs_confirmed: true
□ agrivision preflight → READY (free VRAM, dGPU active, disk, deps, data present-or-downloadable)
□ stage 10/20 → datasets checksum-verified (auth-gated sets staged in data/manual_stage); plot-level splits; partial-label policy set
□ stage 30 → detector trains on 8GB (OOM ladder auto-descopes; subprocess-isolated; resumes across reboots)
□ stage 40 → stress/anomaly head (separate VRAM stage)
□ stage 50 → Tier-1 (+cross-dataset), Tier-2 smoke ("not proof"), Tier-6 BOTH provisional gates green
□ stage 60 → TensorRT FP16 engine built ON THIS LAPTOP
□ stage 70 → TRT accuracy delta < tol AND inference-only ≥30 FPS (Tier-5 HARD GATE)
□ stage 80 → agrivision live on external camera (RGB-only) runs; end-to-end FPS reported
□ tag "field-trial preview" (NOT "production" until Tier-8 + regulatory sign-off)
□ (later, optional) Jetson port: rebuild TRT engine on-device
```

---

*AgriVision Pro v3.1 — Sized for the 4070 Laptop (8GB), guaranteed realtime by an inference-only gate, hardened against OOM/disk/camera/label/flicker pitfalls, built in one resumable autonomous pass, proven by a live camera. Honest capability, safe defaults, measured numbers.*
