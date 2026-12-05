# CADInspect AI

Phase 0 — dataset analysis and component inventory. This release does not yet classify physical components as present or missing. It verifies the supplied inputs, extracts CAD geometry, renders stencil overlays and computes exploratory reference-image differences.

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

Phase 1: CAD-to-real registration quality assessment, classical structural inspection, independent CAD-only and reference-assisted modes, actual presence/absence/review classification and status overlays. See `docs/architecture.md` and `docs/dimensional-inspection.md` for proposed extensions.
