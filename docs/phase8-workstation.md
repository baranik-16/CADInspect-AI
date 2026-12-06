# Inspection workstation (Phase 8)

The desktop-first local client uses Next.js, React and TypeScript. It communicates directly with the Phase 7 API. No bundled sample records, fake metrics, separate database or external AI API are used. CSS, SVG and HTML tables are used instead of a UI framework or charting dependency to keep the installation small.

## Start on Windows

Terminal 1, from repository root (reuse the existing virtual environment):

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Terminal 2, from repository root:

```powershell
Set-Location .\frontend
node --version
npm --version
Copy-Item .env.example .env.local
npm install
npm test
npm run typecheck
npm run smoke
npm run build
npm run dev
```

Run `npm run smoke` only with the backend running and a completed inspection available. The smoke script is read-only; it checks up to ten completed runs, all their image summaries, component counts, evidence paths and the CORS response headers. `NEXT_PUBLIC_API_BASE` in the shell overrides its default endpoint. Next.js reads `.env.local` itself; the smoke script defaults to port 8000. Commit the generated package-lock.json after the local build succeeds. Do not commit `.env.local`, `.next`, `node_modules` or generated inspection data.

## Workflows

- Overview and History: browse stored runs and their lifecycle status. Select Open to reuse an inspection. The catalog endpoint returns at most 200 recent runs.
- Datasets: register a ZIP already in `datasets/`, or upload a ZIP as raw binary. Inspect assembly inventory. Configure the inspection profile, device, budget, geometry and optional per-assembly reference photograph. Submit once; the button is disabled during submission. Real queued/running stages are polled at four-second intervals.
- Inspection: choose a completed run and physical image, search/filter/sort the component inventory. The selected component's projected expected bounding box is shown in each image. CAD coordinates use the inverse translation from the report. The backend's annotation PNGs are composited over the original, not replaced with fictional drawings. Zoom/pan are shared and reset with Fit. Arrow keys pan a focused viewport. Fullscreen and annotated PNG export are available. Component-specific SAM masks, feature-distance images and geometry crops are shown when the server provides them.
- Geometry: read the measured pixel displacements, relative diameter ratios, screening flags and generated diagnostic overlays. Never interpret these as calibrated dimensions or certified tolerances.
- Agent activity: actual stored trace records, stop reason, tool counts and assembly graph nodes/edges. No generated agent conversation.
- Experiments: charts and tables use historical comparison CSVs returned by the API, including ML, fusion, runtime, and synthetic geometry results. Empty datasets stay empty.
- Evidence inspector: append a human review after independent inspection. Machine prediction stays unchanged. Reviewer attribution is not authenticated.
- Diagnostics: API system package versions, hardware and model availability; API documentation link.

## Local acceptance tests

1. Open a stored exhaustive run, select image 0005 and confirm 32 component rows. Check that NOT_VISIBLE and MISSING remain different. Select missing IDs 30 and 31 and inspect both projected locations. Do not interpret them as observed objects.
2. Open exhaustive image 0003, select stencil 10 and inspect its geometry overlay, candidate mask, raw evidence and warning. Check zoom, pan, opacity, fullscreen, keyboard panning and PNG export. Verify that the selection stays aligned after resize.
3. Open adaptive image 0002, select stencil 8, inspect the disagreement and trace. Confirm that a review does not alter the machine prediction.
4. Open Experiments and compare displayed values with the original comparison CSVs. Open Diagnostics and confirm actual hardware.
5. Submit one new classical run and verify the stage/status transitions. Once complete, verify the result and browser reload persistence. A completed inspection is required before querying its images.
6. Stop the backend and confirm the UI reports the connection failure. Restart, refresh and verify history. Test a malformed ZIP and ensure the error is displayed.

## Validation and limitations

Five Node unit tests passed and the read-only smoke script passed against an actual saved five-image Phase 7 CPU report (160 component records). TypeScript source syntax/transpilation was checked using the available compiler. npm registry DNS was unavailable in the authoring environment, so React/Next dependencies were not installed, no full typecheck or production build was executed, and the browser interaction/layout has not been validated. Local installation, build and manual acceptance checks remain required. No lockfile is fabricated.

The frontend highlights expected bounding regions rather than independent physical segmentation on the full image. Observed candidate masks are inspected as local evidence crops. It does not implement a swipe comparison, individual-image upload, configurable detector/tolerance weights, synthetic generation controls or confusion-matrix artifact serving, because the existing API does not expose those operations. RAG copilot and policy experiments remain later phases. The image-space geometry module is not calibrated metrology. Keep both servers bound to loopback; the API has no authentication. Do not deploy confidential recruitment data publicly.
