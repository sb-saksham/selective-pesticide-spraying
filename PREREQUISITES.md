# PREREQUISITES — one-time human gate (§13, config `prereqs_confirmed`)

The autonomous run refuses to start until these are satisfied and you set
`prereqs_confirmed: true` in your config. This protects against starting a
multi-day run before licenses / data / credentials are in place.

> The **smoke** config (`configs/smoke.yaml`) already sets `prereqs_confirmed: true`
> because it uses **synthetic** data and needs no licenses or credentials. Use it to
> prove the pipeline runs end-to-end before doing the real thing.

## 1. Hardware / drivers
- [ ] NVIDIA GPU with ≥8GB VRAM (build target: RTX 4070 Laptop 8GB).
- [ ] On Optimus laptops, ensure the **discrete** GPU is the active CUDA device
      (preflight checks this; if it fails, force the dGPU via your driver settings).
- [ ] NVIDIA driver + CUDA runtime matching the installed torch build
      (this repo pins torch/torchvision to the **cu130** wheel index).
- [ ] ≥80 GB free disk on `work_dir` (configurable via `min_disk_gb`).

## 2. Toolchain
- [ ] [`uv`](https://docs.astral.sh/uv/) installed.
- [ ] `uv sync --extra dev` succeeds (pulls CUDA torch, Ultralytics, OpenCV, etc).
- [ ] Optional extras as needed: `--extra trt` (TensorRT), `--extra stress`
      (anomalib/EfficientAD), `--extra geo`, `--extra api`, `--extra tracking`.

## 3. Datasets (real run only — `[VERIFY-AT-BUILD]` sizes/licenses)
Auth-gated sets are **not** auto-downloaded. Stage them under `data/manual_stage/`:
- [ ] **IP102** (pests) — register, download, place in `data/manual_stage/ip102/`.
- [ ] **Agriculture-Vision** (weed/anomaly zones) — accept challenge terms, download,
      place in `data/manual_stage/agriculture_vision/`.
- [ ] **PlantVillage** (leaf diseases) — verify license; lab backgrounds leak, so
      cross-dataset eval is mandatory (§4.4).
- [ ] Record the real **SHA256 manifest** for each archive in
      `src/agrivision/data/download/registry.py` so the checksum gate is meaningful
      (until then it is presence-only).

Confirm readiness with: `uv run agrivision preflight --config configs/laptop_4070.yaml`
(use `--wait` on `run` to launch before a slow copy finishes).

## 4. Safety / regulatory (before ANY field use)
- [ ] Replace the **provisional** FPR/FNR ceilings (`safety.fpr_ceiling`,
      `safety.fnr_ceiling`) with agronomic/regulatory-approved numbers.
- [ ] Replace the **provisional** per-class max application rates in
      `dose_calculator.py` with label-mandated rates.
- [ ] Complete **Tier-8** real-data validation + regulatory sign-off before any
      "production" claim. Until then the only honest label is **field-trial preview**.

## 5. Flip the gate
When (and only when) the above are satisfied for a **real** run:
```yaml
# configs/laptop_4070.yaml
prereqs_confirmed: true
```
