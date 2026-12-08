# Local application API

Run from the repository root in the existing Python environment:

```powershell
python -m pip install -r requirements-api.txt
python -m pytest -q
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open http://127.0.0.1:8000/docs for interactive OpenAPI documentation. Keep the server running in one terminal; use a second terminal for requests. Do not expose the server to a public network: the app has no authentication or multi-user isolation. Avoid `--reload` during long inspection runs. Use one worker and one server instance per storage directory. The database and artifacts live under ignored `outputs/api/`.

## Workflow

1. GET `/api/datasets/local`, then POST `/api/datasets/register` with `{"filename":"AI_sample_CAD-20261205T122914Z-1-001.zip"}`. Alternatively POST `/api/datasets/upload?filename=sample.zip` with the ZIP file as the raw body (`Content-Type: application/zip`). Upload limit 256 MiB compressed, existing safe extraction limit 2 GiB uncompressed. The service copies, hashes and validates the ZIP and records the assembly inventory. Duplicate ZIP contents reuse the same ID.
2. POST `/api/runs` with `dataset_id`, `profile` (`classical`, `adaptive`, `exhaustive`), `device` (`auto`, `cpu`, `cuda`), `geometry` (boolean), `agent_budget` (0–100), and optional `references` mapping assembly IDs to known-good photo filenames. `exhaustive` always enables geometry; classical and adaptive enable it only when requested. Adaptive can use the trusted local `outputs/phase4_ml/logistic.joblib`. Neural weights must already be cached; no downloads are initiated by a run.
3. Poll GET `/api/runs/{run_id}` for `queued`, `running`, `completed`, or `failed`, and stage (`inspection`, `geometry`, `persisting`). Each new run exposes progress with the stage start, completed and total images for the current stage, and durations for finished stages. Older records return null progress. One worker serializes model access, with at most four outstanding jobs. Interrupted jobs are marked failed on restart; submit a new job to retry. Normal shutdown waits for current jobs. No cancellation or hard per-inference timeout is implemented.
4. GET `/api/runs/{run_id}/images` returns image summaries with stable `image_id` values (e.g. `0001`). GET `/api/runs/{run_id}/images/{image_id}` returns the report, geometry, graph and trace. `/components/{stencil_id}` adds component evidence and reviewer history; `/components/{stencil_id}/reviews` appends an operator decision without mutating the machine prediction. Review attribution is user-entered, not authenticated.
5. GET `/api/runs/{run_id}/images/{image_id}/artifacts` lists available PNGs. Append an exact listed name to retrieve originals, annotated images, candidate masks or geometric overlays. Artifact paths are restricted to known names and contained directories. GET `/api/runs/{run_id}/report` returns a complete JSON report with review history. GET `/api/benchmarks` reads existing Phase 3–6 comparison files, returning null for unavailable experiments; no fake metrics are generated.

## Storage and execution

To verify a populated catalog across versions, stop its writer or take a consistent copy through SQLite's backup API. Point `create_app(project, storage=...)` at a separate directory containing the copy. Starting the new service creates its progress table. Keep the original catalog and its artifact tree available. To inspect original PNGs from a copied catalog, the corresponding run folders must also exist in that storage directory.

SQLite stores immutable dataset inventories, run requests and lifecycle, image reports (including component evidence, geometry, graph and trace as structured JSON), and append-only review rows. Completed image reports and run completion are committed atomically. Large images remain on disk. The worker extracts each registered ZIP once per run and reuses that directory for inspection, geometry and original artifact copies. Progress lives in an additive SQLite table. The service caches one DINO/SAM engine per selected device and a trusted classical model, and reuses them across runs; restart to reload changed model weights. The original CLI and research commands remain available. Previous CLI outputs are not imported into run history automatically, because their dataset provenance has not been verified; benchmark CSVs are read separately.

## Scope and verification

Local single-user prototype, not a production service. No authentication, quota per user, remote worker, cancellation, migration framework, or storage cleanup policy. Synthetic generation remains via research.phase4 CLI; report export is JSON; natural-language copilot is Phase 9. GPU and LangGraph API integration require local validation. Geometry remains provisional pixel-space measurement, not calibrated physical tolerance compliance. Model metadata includes existing inspection provenance where available. The system endpoint reports packages, CUDA availability and cached engine state. Copilot readiness reports whether the configured model appears in the local Ollama catalog.
