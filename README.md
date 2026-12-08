# CADInspect AI

CAD-guided visual inspection workstation for industrial assembly quality assurance. Given a photograph, CAD rendering, instance-ID stencil and JSON component mapping, the engine reports expected component presence, missing locations, uncertain evidence and provisional geometric deviations. It retains the original machine result when a reviewer adds a decision.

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

Three profiles: classical CPU screening, adaptive verification, and exhaustive neural geometry. The adaptive profile uses structural evidence and can consult a locally trained classical classifier. Neural checkpoints are loaded from the local Hugging Face cache. The learned Q-policy is an offline experiment, not a deployed controller.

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
Copy-Item .env.example .env.local
npm ci
npm run build
npm run dev
```

Open http://127.0.0.1:3000. Register the local ZIP from Datasets and run Classical with CPU. Open the API reference at http://127.0.0.1:8000/docs. Run npm run smoke after a run completes. Keep both services local; there is no authentication. `npm ci` requires the committed package-lock.json. For an existing installation, do not overwrite `.env.local` or recreate the virtual environment.

GPU setup, offline checkpoint preparation and classifier training are documented below. Optional copilot: install Ollama, pull `qwen2.5:3b`, and set `$env:CADINSPECT_OLLAMA_MODEL = 'qwen2.5:3b'` before starting Uvicorn. Structured questions do not require a language model.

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

On the supplied five photographs (two assemblies, 160 component-image records), historical CAD-only classical predictions were 60 present, 4 missing, 74 uncertain and 22 not visible. Adaptive inspection retained four missing predictions but increased uncertainty to 79. Exhaustive fusion returned 59 present statuses, one anomaly, four missing, 74 uncertain and 22 not visible. These are prediction counts, not accuracy. The best mean held-out synthetic missing F1 was 0.7083 for classical logistic regression; two assemblies and provisional source labels limit generalisation. Q-learning was less effective and remains undeployed. Single-run hybrid timing fell from 84.416 s to 35.750 s in the adaptive profile on the development laptop, but the outputs differ and repeat benchmarking is required. Exhaustive geometry produced 59 provisional candidate measurements, not verified millimetre measurements. Independent visual review is required before reporting real-image metrics.

## Data handling

All inference and retrieval can run locally after dependency and checkpoint downloads. Never commit confidential datasets, generated images, database files, model weights, environment files or dependencies. Preserve the local dependency lock and record the exact environment for reproduction.
