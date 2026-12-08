# CADInspect AI 2.0

CAD-guided visual inspection workstation for industrial assembly quality assurance. Given a photograph, CAD rendering, instance-ID stencil and JSON component mapping, the engine reports expected component presence, missing locations, uncertain evidence and provisional geometric deviations. It retains the original machine result when a reviewer adds a decision.

## Assignment deliverables

1. **Working component inspection.** The CLI and workstation report every expected stencil ID, highlight present components in both images and mark the expected locations of missing components in the photograph. Hidden and uncertain components have separate statuses.
2. **Dimensional inspection architecture.** The [proposed calibrated 3D design](docs/dimensional-inspection.md) covers physical capture, pose, correspondence, measurements, uncertainty and documented tolerance decisions. The working prototype provides a provisional image-space screen.

The [Version 2 release review](docs/v2-release-review.md) documents both assembly cases, the comparison with `v1.0.0`, and the evidence limits.

## Architecture

```mermaid
flowchart TD
 A[Photo CAD stencil JSON] --> B[Validated ingestion and registration]
 B --> C[OpenCV structural evidence]
 C --> D[Optional DINOv2 and SAM]
 C --> E[Adaptive LangGraph supervisor]
 E --> D
 D --> F[Guarded fusion and correspondence]
 C --> F
 F --> G[Reports and provisional geometry]
 G --> H[FastAPI and SQLite]
 H --> I[Next.js workstation]
 H --> J[Read-only SQLite and hybrid document retrieval]
 J --> K[Optional local Ollama cited excerpts]
```

The classical profile runs on CPU with OpenCV. Adaptive verification chooses bounded evidence acquisitions through LangGraph. Exhaustive inspection adds cached DINOv2 and SAM evidence and provisional geometry. The experimental classifier remains in shadow mode, and the Q-learning policy runs only in offline experiments.

## Windows quick start

From the repository root, use Python 3.12 x64 and Node.js 22. Place the authorised dataset ZIP in `datasets/`. Do not publish the supplied dataset.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt -r requirements-api.txt
python -m pytest -q
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

In a second terminal:

```powershell
Set-Location frontend
if (-not (Test-Path .env.local)) { Copy-Item .env.example .env.local }
npm.cmd ci
npm.cmd run build
npm.cmd run start
```

Open the [workstation](http://127.0.0.1:3000/) and register the authorised ZIP from Datasets. Choose Classical and CPU, start the run, then open each assembly in Inspection Studio. Run `npm.cmd run smoke` after a job completes. The [local API reference](http://127.0.0.1:8000/docs) documents the endpoints. Keep both services on loopback. The application is single-user, and the [release review](docs/v2-release-review.md) records unresolved Python advisories.

The core workflow runs without downloaded checkpoints or an LLM. For GPU and cached checkpoints, follow the [vision setup guide](docs/phase2-vision.md). For optional document excerpt selection, install Ollama, pull `qwen2.5:3b`, and set `$env:CADINSPECT_OLLAMA_MODEL = 'qwen2.5:3b'` before starting Uvicorn. Structured inspection questions are answered from saved records.

## Inspection CLI

```powershell
$Dataset = '.\datasets\AI_sample_CAD-20261205T122914Z-1-001.zip'
python -m backend.inspection.cli $Dataset --out outputs/inspection_cad_only
python -m research.phase11 --help
```

Each inspection produces JSON, CSV and annotated CAD/photograph views. Dashed physical-image missing regions are projected expected locations, not observed outlines. NOT_VISIBLE is not MISSING. Uncertain results require review. Position and size are image-space screening values, not calibrated tolerances.

## Research and operating guides

- [Architecture](docs/architecture.md) and [dimensional inspection](docs/dimensional-inspection.md)
- [Classical inspection](docs/phase1-inspection.md)
- [DINOv2 and SAM setup](docs/phase2-vision.md)
- [Fusion](docs/phase3-fusion.md)
- [Synthetic dataset and supervised ML](docs/phase4-ml.md)
- [Adaptive LangGraph inspection](docs/phase5-agent.md)
- [Geometry and production 3D architecture](docs/phase6-geometry.md)
- [REST API](docs/phase7-api.md)
- [Frontend](docs/phase8-workstation.md)
- [Copilot](docs/phase9-copilot.md)
- [Offline Q-learning](docs/phase10-policy.md)
- [Final review, evaluation and release](docs/phase11-evaluation.md)

## Evaluation status

See the [Version 2 technical progress record](docs/v2-progress.md) for paired registration, fusion, supervisor and backend checks.

The supplied development set has five photographs from two assemblies and 160 component-image records. In the 60 binary-labelled records, all three profiles found the four labelled missing examples. Decisive coverage on that subset was 59/60 for classical and exhaustive, and 55/60 for adaptive. The remainder of the dataset included 78 unsure and 22 not-visible labels. The reviewed subset is too small and closely tied to development to establish generalisation. The paired Version 1 and Version 2 runs preserved the recorded component decisions. See the [release review](docs/v2-release-review.md) for the registration comparison, negative ML results and screening limits.

## Data handling

All inference and retrieval can run locally after dependency and checkpoint downloads. Never commit confidential datasets, generated images, database files, model weights, environment files or dependencies. Preserve the local dependency lock and record the exact environment for reproduction.
