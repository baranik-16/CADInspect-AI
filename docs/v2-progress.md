# CADInspect AI 2.0 progress

## 7 December 2026 · Milestone 0

**Scope.** Establish a verified Version 1 reference on `upgrade/v2` at `991b59c`. Read the source, local research artifacts and phase notes. Execute the existing checks and trace the local client, API and persisted reports. Deliver [the audit](v2-audit.md) and [the implementation roadmap](v2-roadmap.md).

**Delivered.** The audit covers registration and component validity, fusion, evaluation, agent behavior, geometry, Copilot, job lifecycle, frontend and dependency security. The roadmap records planned files, dependencies, evaluation gates and the inspection studio design. This milestone consists of these three documents.

**Verification.**

- `.venv\Scripts\python.exe -m pytest -q -o faulthandler_timeout=25`: 89 passed and 3 warnings. The explicit `tests` run passed the same 89 tests. `.venv\Scripts\python.exe -m pip check`: clean.
- From `frontend`, `npm.cmd test`: 5 passed. `npm.cmd run typecheck` and `npm.cmd run build`: passed. `npm.cmd audit --json`: zero findings. Installed Python audit output recorded 102 entries for six packages, with two CUDA wheels skipped.
- With the local CADInspect API running on port 8001, `npm.cmd run smoke` verified one dataset, six stored runs and 30 images. A fresh classical CPU job used isolated storage, completed in 20.571 s and preserved 160 component-image rows.
- Browser checks used the existing production frontend build, the second assembly's missing-component filter and linked highlights, real evidence crops, provisional geometry, the stored adaptive trace, cited offline Copilot, and the reviewed-subset experiment. Local Ollama's document question used the offline fallback with four cited passages.
- Reconciled the repeated CLI timing CSV to six run summaries and matched the review manifest and label rows to the local ZIP by hash. Empty, unsure and hidden labels remain visible in the research denominators.

**Reproduction.** From the repository root, use `.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8001 --workers 1` if port 8000 is occupied. In a second PowerShell terminal, enter `frontend`, set `$env:NEXT_PUBLIC_API_BASE = 'http://127.0.0.1:8001'`, build with `npm.cmd run build`, then use `npm.cmd run start` and `npm.cmd run smoke`. Port 3000 remains the frontend origin. The environment override is shell-local. Saved inspection records and isolated CPU audit artifacts are under ignored `outputs/`.

**Open evidence.** Clean Windows installation, full browser interaction coverage, fresh adaptive/exhaustive inference, CUDA advisory review, independent labels and any Version 2 performance comparison remain open. Milestone 0 adds documentation only. Copilot's existing startup index includes new Markdown files under `docs/`, so these pages become eligible for documentary retrieval after a restart.

## Milestone status

| Milestone | Status |
| --- | --- |
| 0 · Audit, baseline and roadmap | Complete |
| 1 · Registration and component identity | Planned |
| 2 · ML, vision and fusion | Planned |
| 3 · Inspection supervisor | Planned |
| 4 · Grounded Copilot | Planned |
| 5 · Geometry, backend and performance | Planned |
| 6 · Workstation implementation | Planned |
| 7 · Research validation and release verification | Planned |
| 8 · Documentation and submission preparation | Planned |
