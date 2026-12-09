# CADInspect AI 2.0

CADInspect AI compares a photo of a physical assembly with its CAD rendering to answer **which expected parts are present, which appear to be missing, and which need a closer look**. An instance-ID stencil identifies each expected region in the CAD view, and a JSON mapping gives each region its component name. The local workstation shows the two views side by side, lets a reviewer inspect evidence for each decision, and preserves the machine result alongside any human review.

## Assignment deliverables

1. **Working component inspection.** The CLI and workstation report every expected stencil ID, highlight present components in both images and mark the expected locations of missing components in the photograph. Hidden and uncertain components have separate statuses.
2. **Dimensional inspection architecture.** The [proposed calibrated 3D design](docs/dimensional-inspection.md) covers physical capture, pose, correspondence, measurements, uncertainty and documented tolerance decisions. The working prototype provides a provisional image-space screen.

The [Version 2 release review](docs/v2-release-review.md) documents both assembly cases, the comparison with `v1.0.0`, and the evidence limits.

## How an inspection works

1. **Register the images.** In **Datasets**, register the authorised ZIP and start an inspection. The engine validates the four inputs and estimates CAD-to-photo alignment. Quality checks can withhold physical overlays when alignment fails.
2. **Find and match evidence.** The engine projects the expected stencil regions into the photo and looks for local structural cues, such as the outline of a bolt head or the appearance of an empty hole. Spatial gates constrain matches, and one-to-one assignment allows candidates to stay unmatched when repeated parts are ambiguous.
3. **Check uncertain cases.** The Classical profile uses OpenCV on CPU. Adaptive uses LangGraph to select, execute and verify additional evidence within a budget. Exhaustive can add cached DINOv2 descriptors and SAM segmentation candidates. A mask alone does not establish presence.
4. **Inspect the result.** In **Inspection Studio**, select a completed run and image, then choose a component to compare its CAD and photo evidence. Missing overlays mark the expected location. Uncertain and not-visible results remain separate, so a hidden part does not count as missing. Geometry shows supported measurements in image space.
5. **Review and export.** Add a review decision, open the saved report, or ask **Copilot** about the selected run. Copilot reads stored inspection facts and cites its sources. It can also retrieve documentation and optionally use a local Ollama model to select relevant excerpts.

## Demo screenshots

These screenshots come from the running Version 2 workstation. They show saved results, traces and aggregate metrics. The assignment photos and CAD inputs are kept private.

### Adaptive verification

![Agent observability showing a LangGraph execution timeline, tool budget, stopping reason and evidence](docs/demo/agent-observability.jpg)

The agent used nine of twelve available attempts on this image and stopped when the queue was complete. Selecting a step shows why that tool ran and what it measured.

### Inspection Copilot

![Inspection Copilot reporting two missing component predictions with citations from the selected report](docs/demo/inspection-copilot.jpg)

In offline evidence mode, Copilot reports two missing component predictions and cites the image report and both component records.

### Evaluation

![Research dashboard comparing decisive coverage across three profiles on 60 labelled development records](docs/demo/reviewed-evaluation.jpg)

The evaluation view shows decisive coverage and the review counts behind it. Coverage is the share of labelled records that received a present or missing decision.

## Architecture

```mermaid
flowchart TD
 UI[Next.js workstation] -->|Start job or view result| API[FastAPI]
 API --> Input[Photo, CAD, stencil and JSON]
 Input --> Register[Validate input and register images]
 Register --> CV[OpenCV structural evidence]
 CV --> Fusion[Candidate matching and guarded fusion]
 CV --> Agent[Optional adaptive LangGraph supervisor]
 Agent --> Fusion
 CV --> Models[Optional cached DINOv2 and SAM]
 Models --> Fusion
 Fusion --> Result[Component decisions, overlays and provisional geometry]
 Result --> Store[SQLite records and PNG artifacts]
 Store --> API
 Store --> Copilot[Read-only grounded Copilot]
 Docs[Project documentation] --> Copilot
 Copilot --> API
```

[`backend/inspection`](backend/inspection) handles registration, evidence and decisions. [`backend/api`](backend/api) manages jobs and report access. It persists run and review records in SQLite and keeps exported images in run folders. [`frontend`](frontend) provides the Next.js workstation. Copilot answers numeric inspection questions from stored records and retrieves project documentation for explanations. The experimental classifier remains in shadow mode, and the Q-learning policy runs only in offline experiments. See the [system architecture](docs/architecture.md) for details and the [calibrated 3D design](docs/dimensional-inspection.md#calibrated-3d-production-architecture) for the proposed capture and measurement system.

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
