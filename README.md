# CADInspect AI

Phase 1 — CAD-guided component inspection, building on Phase 0 dataset analysis and component inventory. The baseline uses structural and peer evidence, optionally augmented by reference-image changes.

## Windows 11 quick start

Open PowerShell in the extracted project directory (the directory containing `requirements-core.txt`). Python 3.12 x64 is recommended; the starter was actually tested on Linux Python 3.13.5, not Windows. Install Python from https://www.python.org/downloads/windows/ if necessary.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m backend.inspection.analyze '.\datasets\AI_sample_CAD-20261205T122914Z-1-001.zip' --out '.\outputs\dataset_analysis'
```

Place the original dataset ZIP in `datasets` before running the final command. A dataset directory can also be passed instead of the ZIP. No activation, GPU, Docker, network API or model checkpoint is required. Installation does require internet access unless wheels are already available. Optional activation: `.\.venv\Scripts\Activate.ps1`. If blocked, keep using the explicit virtual-environment interpreter above.

## Outputs

- `summary.json`: dataset counts, dimensions, visibility, alpha validity and warnings.
- `assembly_01/components.csv` and `.json`: Case 1 component inventory.
- `assembly_02/components.csv` and `.json`: Case 2 component inventory.
- `cad_stencil_overlay.png`: original-resolution CAD component ID visualization (colors identify IDs, not inspection status).
- `change_diagnostics.csv`: raw and fully opaque pixel differences in Case 1 against the apparent reference candidate, without alignment. These are NOT defect labels or presence predictions.

The `--min-pixels` argument controls the initial low-resolution heuristic, default 100. The mask decoder accepts a single-channel 8-bit mask or a red-only RGB/RGBA ID mask. All inputs must share the same dimensions in Phase 0. JSON schema currently supports one mask mapping per file. The source ZIP is not included with the code, and generated outputs must not be published without permission.

## Verification

The supplied dataset was processed using the starter on Linux with Python 3.13.5, NumPy 2.3.5, Pillow 12.3.0, OpenCV 4.13.0.92 and pytest 9.0.2. Eight automated tests passed. Windows execution and a clean isolated dependency installation remain to be verified by the user. The environment included both OpenCV distributions; this project specifies only the headless distribution.

## Next milestone

Phase 2: pretrained visual features and independently observed candidate masks. See `docs/architecture.md` and `docs/dimensional-inspection.md` for proposed extensions.

## Phase 1 — CAD-guided structural inspection

Phase 1 adds a CPU-only baseline. The original analysis CLI is unchanged. Run the commands below from the repository root with the existing virtual environment; no new dependencies are required.

```powershell
python -m pytest -q
python -m backend.inspection.cli '.\datasets\AI_sample_CAD-20261205T122914Z-1-001.zip' --out '.\outputs\inspection_cad_only'
python -m backend.inspection.cli '.\datasets\AI_sample_CAD-20261205T122914Z-1-001.zip' --reference 'AI_sample_CAD=BG_00.png' --out '.\outputs\inspection_reference'
```

Only run the reference-assisted example if you have reviewed BG_00.png as an appropriate reference candidate. The reference image itself is inspected in CAD-only mode. Any assembly without an explicit reference uses CAD-only mode. Failed reference registration also falls back to CAD-only; the report records this. The core does not use a filename or a stencil ID as a defect label.

Each run produces a summary.json plus per-image inspection.json, components.csv, cad_inspection.png and real_inspection.png. Presence, visibility, anomaly and geometry statuses are distinct. Real overlays are projected CAD regions, not observed segmentation masks; absent, anomalous and uncertain regions use dashed outlines. Small or highly fragmented regions are recorded in CSV/JSON rather than cluttering the image. FAIL means at least one predicted missing part; REVIEW includes uncertain/anomalous/unobservable parts; PASS requires every part to be predicted present. None of these are certified industrial decisions.

Use `--thresholds configs/phase1.json` to set the documented defaults explicitly; `--min-pixels` controls the low-resolution gate. See `docs/phase1-inspection.md` for evidence logic, registration constraints, test results and next steps.

## Phase 2 — Pretrained vision evidence

Optional `--vision dino` or `--vision dino-sam` adds local DINOv2 patch similarity and SAM candidate geometry to the existing inspection reports. The default remains `--vision off`. Neural evidence does not change Phase 1 labels until calibrated fusion is implemented. See [Phase 2 setup and limitations](docs/phase2-vision.md) for Windows installation, smoke tests and output interpretation.

## Phase 3 — Provisional hybrid fusion

```powershell
python -m pip install -r requirements-fusion.txt
python -m pytest -q
python -m backend.inspection.cli '.\datasets\AI_sample_CAD-20261205T122914Z-1-001.zip' --vision dino-sam --device cuda --offline --fusion --out '.\outputs\inspection_fused'
```

Fusion is opt-in and preserves baseline decisions in the report. See [Phase 3 methodology and limits](docs/phase3-fusion.md). All reported similarities and assignment costs are heuristic evidence, not probabilities or certified physical measurements.

## Phase 4 — Experimental synthetic data and supervised ML

Use `python -m research.phase4 --help` for the source-review, generation, training and shadow-scoring commands. Install `requirements-ml.txt`. See [Phase 4 experiment guide](docs/phase4-ml.md) for exact PowerShell commands, reproducible evaluation, optional neural evidence and limitations. Models never override live inspection decisions. Synthetic metrics are not real-world accuracy.

## Phase 5: adaptive verification

Install `requirements-agent.txt`; use `--agent` and optionally `--agent-model outputs/phase4_ml/logistic.joblib`, `--vision dino-sam`, `--agent-budget 12`. See [adaptive verification](docs/phase5-agent.md) for commands and limitations. Previous inspection commands remain unchanged.

### Phase 6 — Geometry screening
See [geometry methodology and production metrology architecture](docs/phase6-geometry.md). Run `python -m research.phase6 inspect DATASET --reports outputs/inspection_fused --out outputs/geometry_fused` and `python -m research.phase6 evaluate outputs/phase4_synthetic --out outputs/phase6_eval`. Optional reference-template experiment: `python -m research.phase6 evaluate-reference outputs/phase4_synthetic --out outputs/phase6_reference_eval`. Measurements are provisional pixel-space candidate diagnostics; no physical tolerance acceptance is asserted.

### Phase 7 — Local API

Install `requirements-api.txt`, then run `python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000 --workers 1`. Open `/docs` for Swagger UI. See [Phase 7 API guide](docs/phase7-api.md) for dataset registration, job polling, artifacts, review history and benchmark endpoints. Keep the API on loopback; it is a single-user development service without authentication.

### Phase 8 — Inspection workstation

The Next.js frontend lives in `frontend/`. It reads the Phase 7 API, not static demonstration data. Run Uvicorn on `127.0.0.1:8000`, then in another terminal run `npm install` and `npm run dev` from `frontend/`. Open `http://127.0.0.1:3000`. Use History to inspect previous completed runs without submitting another job. See `docs/phase8-workstation.md` for the verification checklist and current limitations.
