# CADInspect AI 2.0 workstation

The Windows-native frontend uses Next.js, React and TypeScript. It connects to the local FastAPI service and displays saved inspection records, evidence artifacts and benchmark data.

## Start locally

From the repository root, start the backend with the existing virtual environment.

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

In a second terminal, run the frontend.

```powershell
Set-Location .\frontend
npm.cmd ci
npm.cmd test
npm.cmd run typecheck
npm.cmd run build
npm.cmd run start
```

Open [the workstation](http://127.0.0.1:3000/). The frontend defaults to API port 8000. Set `NEXT_PUBLIC_API_BASE` in `frontend/.env.local` before building for a different address. Run `npm.cmd run smoke` with a completed inspection available. The command verifies saved report counts, component detail, PNG responses and CORS for up to ten completed runs.

## Workflows

- **Overview** shows the local catalog, run results, prediction distributions, dataset inventory, profile timings and system health.
- **Inspection Studio** links the CAD and physical views. Drag in either viewer or use the arrow keys while it has focus. Use plus and minus for zoom and Home for Fit. The side-by-side view works with saved per-frame projected regions. A comparison wipe is available for accepted identity registration. Select a region or inventory row to see component evidence. The saved annotated PNG can be exported, and the run report is available as JSON.
- **Evidence inspector** shows expected crops, candidate evidence and machine reasoning when recorded. Human reviews are appended separately in the API catalog. A username in the form is reviewer attribution for this local workstation.
- **Geometry** shows image-space displacement, overlap, relative size, screening flags and a heuristic registration allowance. Blue marks the expected outline, orange the candidate outline and white the centroid displacement on available geometry overlays. Physical measurements require calibration.
- **Agent observability** shows only recorded phases, tool attempts, selection reasons, verification details, review IDs and remaining budget. Older traces retain their recorded timeline when phase transitions are unavailable.
- **Research** charts the historical data returned by the API. The reviewed development subset and synthetic holdouts have separate collections with metric context.
- **Copilot** takes optional run, image and component context. Structured facts come from records. Documentation answers may use the optional local model to select excerpts. The UI shows response progress, offline mode, sources and grounded text. Conversation history is stored in the current browser profile.
- **Datasets, run history and diagnostics** cover ZIP registration, run submission, progress, comparison and local runtime details. Comparison deltas summarize available predictions across each selected run.

## Validation

The production workstation was exercised at 1440 × 900, 1920 × 1080 and 390 × 844. Browser checks covered loading and API outage recovery, projected selection, component search and filtering, linked keyboard pan and zoom, Fit, fullscreen, the comparison wipe, PNG export, review persistence across restart, scoped offline citations, a cited answer from the local Ollama model, recorded workflow evidence, research charts, run comparison, mobile navigation and inspection submission. The smoke script reopened fifteen images and checked 480 saved component records through their image reports and associated API routes. Ten frontend tests, TypeScript checking and the Next.js production build passed. The backend regression run passed 109 tests with three existing warnings.

Nine JPEGs were captured from the production app using the isolated catalog. The capture set is local to the implementation chat. Inspection photos and outputs belong outside Git.

The Studio shows projected expected regions in the full image. Available observed candidate masks appear in the evidence inspector as crops. Geometry remains a provisional 2D screen. Confidence and accuracy require independent evaluation, and historical elapsed times are single-run observations.
