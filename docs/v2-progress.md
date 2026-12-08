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

## 8 December 2026 · Milestone 1

**Delivered.** Shared discovery validates case-insensitive assembly and photo identities for the CLI and API before writing reports. Registration uses exterior anchors with compatible edge direction and spatial support. It prefers a strong identity fit, then tests bounded translation and in-plane rotation and scale. Non-identity fitting screens for competing placements and search-boundary fits. Accepted reports include forward and inverse transforms, fit diagnostics and a revision. New component rows carry expected regions in the original CAD and photo frames. Inspection, neural crops, geometry and overlays share the registration; the workstation continues to read translation-only Version 1 reports.

**Detection and correspondence.** The engine records projected area and island count, then measures the dominant coherent island. Fragmentation and substantial clipping trigger review. Surrounding context excludes other islands of the same component and coherent nearby parts from the same fastener family. A dark core or one-sided contour can veto a raised-head presence prediction. Confirming absence still requires corroborating peer evidence. Neural proposals use one-to-one assignment with spatial gates and a competing-match margin. Ambiguous proposals cannot promote presence or supply matched SAM geometry. Split islands appear as separate projected contours in the overlay.

### Actual comparisons

Archived `v1.0.0` (`991b59c`) and reran it with the same ZIP, installed packages, and CLI options as Version 2. Classical ran on CPU. Fused used cached DINOv2 Small and SAM ViT-Base on CUDA. All five original photographs used identity registration in all four runs.

| Paired inspection | Per-component result | Reviewed-subset result |
| --- | --- | --- |
| Classical V1 to V2 | 0/160 changes in status or presence. Both produced 60 present, 4 missing, 74 uncertain and 22 not visible. | Both returned 4/4 labelled missing, zero false-present and false-missing, and 59/60 decisive coverage. |
| Fused V1 to V2 | 0/160 changes in status or presence. Both produced 59 present, 4 missing, 1 anomalous, 74 uncertain and 22 not visible. Version 2 recorded 63 matched proposals. | Same result as classical on these labels. |

The reviewed subset contains 56 present and 4 missing labels, with 78 unsure and 22 hidden rows outside the binary denominator. Its missing F1 stayed at 1.000. The labels come from the development dataset. The experiment supports baseline parity on these five photographs. Version 2 reopened all five legacy classical reports for geometry and generated 59 provisional measurements on its fresh fused reports. Single-run timing logs are retained locally and were collected amid other verification activity, so they provide no speed conclusion.

The registration probe took the same five real photographs to a 1,000-pixel-long-side grid, injected the fixed transformations below, and compared the fitted transform with the injection at the four corners of the CAD foreground bounding box. A success required both acceptance and at most 4 px corner RMS. This tests response to known perturbations on near-aligned photos. The original alignment itself is approximate.

| Injected case | V1 accepted | V1 within 4 px | V2 accepted | V2 within 4 px |
| --- | ---: | ---: | ---: | ---: |
| Native | 5/5 | 5/5 | 5/5 | 5/5 |
| Translation (+8, −6 px) | 1/5 | 1/5 | 5/5 | 5/5 |
| +5° and 3.5% enlargement | 0/5 | 0/5 | 1/5 | 0/5 |
| −5° and 4% reduction | 4/5 | 0/5 | 5/5 | 4/5 |
| +18° and 15% enlargement | 0/5 | 0/5 | 0/5 | 0/5 |

Version 2's median accepted corner RMS was 3.00 px for translation and 2.59 px for the reduced rotation. The one accepted enlarged rotation had 4.34 px RMS. In a separate paired synthetic control, Version 1 called a bright-rimmed dark hole present and Version 2 abstained. The tests also cover known transforms on asymmetric synthetic outlines, competing fits, dense clutter, and a proposal that could belong to either of two fasteners.

**Verification.** 99 Python tests passed with the three previously observed warnings. Seven frontend tests, type checking, production build, `pip check`, and artifact smoke checks passed. A fresh CPU job in an isolated API catalog processed five photos and progressed through inspection, geometry, persistence and completion. The production browser opened the new Test Case 2 report, filtered to two missing rows, and showed the selected expected region in both image panes.

**Reproduction.** Create `outputs/v2-m1/` for local experiment artifacts. Export the comparator with `git archive --format=zip --output=outputs/v2-m1/v1-source.zip v1.0.0` and extract it to `outputs/v2-m1/.v1-source`. From each source tree, run the inspection commands with the same absolute ZIP path and existing virtual-environment Python. Choose distinct absolute output directories for the classical and fused runs of each version.

```powershell
& $Python -m backend.inspection.cli $Dataset --out $ReportDirectory --offline
& $Python -m backend.inspection.cli $Dataset --out $FusedDirectory --offline --vision dino-sam --device cuda --fusion
```

From the Version 2 repository root, replay geometry and evaluate the paired reports. Use all four report directories to reproduce the table.

```powershell
& $Python -m research.phase6 inspect $Dataset --reports $FusedDirectory --out $GeometryDirectory
& $Python -m research.phase11 evaluate $Dataset --labels outputs/phase11_review/labels.csv --reports $V1Report --reports $V2Report --out outputs/v2-m1/paired-review
```

From the Version 2 root, run the probe against Version 1 by setting `$env:PYTHONPATH` to the absolute archive extraction path and running `& $Python research/registration_probe.py $Dataset --out outputs/v2-m1/v1-registration.json`. Set it to the Version 2 repository root and repeat for Version 2. The final experiment files are under `outputs/v2-m1/`, including `v2-registration-oriented.json`, `v2-oriented-classical/`, `v2-oriented-fused/` and `paired-review/`.

**Next milestone.** Ready for controlled ML and fusion ablations against the preserved baseline. The positive-scale perturbation, strong perspective changes, occlusion, and ambiguous repeated parts remain weak cases. Use independent labels and pose-diverse data before changing deployment thresholds. Candidate geometry remains provisional in pixels and ratios. The dependency advisory triage from Milestone 0 remains open.

## Milestone status

| Milestone | Status |
| --- | --- |
| 0 · Audit, baseline and roadmap | Complete |
| 1 · Registration and component identity | Complete |
| 2 · ML, vision and fusion | Planned |
| 3 · Inspection supervisor | Planned |
| 4 · Grounded Copilot | Planned |
| 5 · Geometry, backend and performance | Planned |
| 6 · Workstation implementation | Planned |
| 7 · Research validation and release verification | Planned |
| 8 · Documentation and submission preparation | Planned |
