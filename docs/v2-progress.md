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

## 8 December 2026 · Milestone 2

**Delivered.** Phase 4 now records the source-review file and input fingerprints, seeded transformation parameters, feature-file hash, and checkpoint revisions. An opt-in stress set adds recessed bright-rim holes and cast shadows. The locked evaluator checks sample and source identities before fitting, holds out whole assemblies, and excludes every stress case from training. It writes paired predictions, per-fold and pooled results, and per-defect results. A separate replay tests the actual fusion code with DINO only, local SAM overlap, and guarded one-to-one association. The normal inspection and historical Phase 4 commands keep their interfaces.

Fixed a SAM ranking bug that let a mask with insufficient valid pixels outrank a usable alternative. The 95% valid-support requirement now runs before ranking, matching the downstream fusion and geometry gate. The controlled regression demonstrates the usable candidate being retained. All 160 decisions and saved SAM proposals in the fresh fused run matched the Milestone 1 fused comparator.

### Locked synthetic results

Seed 42 generated 192 cases from 16 provisional source components across two assemblies. The folds trained on 24 and 72 standard binary cases and tested on 72 and 24 respectively, with 24 and 8 additional stress cases. The remaining 64 geometry and review cases stayed outside the binary metrics. Classical, DINO, SAM, and head-evidence variants used the same held-out rows. The full decision threshold was 0.50, with a separately reported selective policy using 0.35 and 0.65. Imputation, scaling and fitting ran inside each training fold. Scores are uncalibrated.

| Variant on standard synthetic cases | Missing precision | Missing recall | Missing F1 | False present | False missing | Decisive coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Structural rules | 0.667 | 0.063 | 0.114 | 12 | 1 | 71/96 |
| Classical logistic | 0.617 | 0.906 | **0.734** | 3 | 18 | 96/96 |
| Classical + head measurements | 0.540 | 0.844 | 0.659 | 5 | 23 | 96/96 |
| Classical + DINO | 0.379 | 0.781 | 0.510 | 7 | 41 | 96/96 |
| Classical + SAM | 0.632 | 0.750 | 0.686 | 8 | 14 | 96/96 |
| Classical + DINO + SAM | 0.514 | 0.594 | 0.551 | 13 | 18 | 96/96 |
| Classical + head measurements + DINO + SAM | 0.524 | 0.688 | 0.595 | 10 | 20 | 96/96 |

On the 32 additional stress cases, full-coverage classical + SAM scored 0.889 missing F1 versus 0.821 for classical logistic. Both caught 16/16 rimmed holes. They falsely called 4/16 and 7/16 shadowed present parts missing, respectively. Selective classical + SAM scored 0.970 at 26/32 coverage on the stress set and 0.678 at 75/96 on the standard cases, where it marked seven missing examples present. Removing the structural head veto changed 0/128 binary decisions in this suite. These stress variants share source photographs with the standard cases in their own held-out fold. The favourable SAM result is specific to the synthetic stress set.

### Real-image replay

Replayed the Milestone 1 classical records and a fresh CUDA fused run over all five original images. Classical had 60 present, 4 missing, 74 uncertain and 22 not visible. Each neural replay flagged the same one anomaly without changing presence. All four variants had 59/60 decisive coverage, four correct missing predictions, and zero false-present and false-missing predictions on the existing 60 binary labels. The remaining 100 rows were unsure or hidden. The controlled repeated-fastener fixture produced two presence promotions with local overlap alone and two abstentions with guarded association. The original dataset did not exhibit that decision difference. The seven-feature shadow interface, cached checkpoints and deployed fusion policy were retained. The new evaluation produces no deployable model.

**Runtime evidence.** The observed generation command took 155.746 s including checkpoint loading and produced 133,192,021 bytes of artifacts. The generator measured 0.684 s in local classical evidence and decisions and 83.111 s in combined DINO/SAM evidence and diagnostic-image writes. The fresh fused CLI run took 61.615 s. The in-memory replay took 0.009 s and reused saved evidence. These are single-run observations for distinct workloads. Isolated per-model timing, memory peaks and repeated latency remain open.

**Verification.** The full Python regression suite passed 103 tests with the same three warnings as Milestone 1, and `pip check` passed. The new tests exercise a competing invalid SAM mask, stress determinism, source-collision rejection, split and feature tamper checks, and the repeated-fastener association comparison. The real replay verified its guarded output against the saved fresh inference decisions.

**Reproduction.** From the repository root with the existing Windows environment and cached DINOv2 Small and SAM ViT-Base, use new destinations under ignored `outputs/`. `$Dataset` is the original ZIP path and `$Python` is the existing virtual-environment interpreter. The classical report directory comes from the Milestone 1 reproduction above. The lock records full checkpoint hashes and exact train and test membership.

```powershell
& $Python -m research.phase4 generate $Dataset --manifest outputs/phase4_review/sources.csv --out outputs/v2-m2/generated --repeats 1 --seed 42 --provisional --stress-controls --vision dino-sam --device cuda --offline
& $Python -m research.phase4_ablation lock outputs/v2-m2/generated --out outputs/v2-m2/splits.json --seed 42
& $Python -m research.phase4_ablation evaluate outputs/v2-m2/generated --lock outputs/v2-m2/splits.json --out outputs/v2-m2/ablation
& $Python -m backend.inspection.cli $Dataset --out outputs/v2-m2/fused --vision dino-sam --device cuda --offline --fusion
& $Python -m research.fusion_replay --dataset $Dataset --labels outputs/phase11_review/labels.csv --classical outputs/v2-m1/v2-oriented-classical --fused outputs/v2-m2/fused --out outputs/v2-m2/real-replay
```

**Remaining work.** Milestone 3 can use the existing guarded fusion and measured replay evidence to test budgeted acquisition. Independent assemblies, independently reviewed negatives, and measured cold and warm device costs are still needed before revising the live evidence thresholds or replacing the shadow classifier.

## 8 December 2026 · Milestones 3–5

**Adaptive inspection.** The LangGraph supervisor now assesses, plans, executes and verifies per image. It chooses the next operation from the evidence already measured, consumes budget on attempts, and records remaining budget, validation outcomes, evidence and review decisions. Missing tools degrade gracefully. A transient inference error gets at most one retry. The current guarded presence policy and optional seven-feature shadow model remain in use.

**Paired adaptive result.** Archived `d853710` and ran both policies against the same ZIP and cached CUDA models with a 12-attempt image budget. The baseline ran 54 calls (16 multiscale, 34 DINO, 4 SAM), and the revised policy ran 53 (16, 32, 5). The final API run reproduced all 160 component decisions from the baseline, including 55 present, 4 missing, 79 uncertain and 22 not visible. Both found the four labelled missing examples and reported 55/60 decisive coverage on the reviewed development subset, with no false-present or false-missing predictions. One fresh CLI pair took 34.163 s and 34.126 s. These observations do not support a speed claim.

**Copilot.** The document index now combines lexical and latent semantic retrieval using existing local dependencies. Structured facts still come from scoped SQLite records. Follow-ups can use an explicit prior context, and structured citations carry relative API URLs. The optional loopback model selects exact sentence references, with catalogue readiness checks and offline fallback. On one calibration question, the live `qwen2.5:3b` return used one cited excerpt in 7.82 s. The offline request returned four cited passages in 0.009 s. These are observations for one question. The isolated inspection smoke followed both component citation URLs from a separate question and received HTTP 200.

**Geometry.** The 2D screen checks candidate coherence, valid support and competing same-family components. Its position flag records whether a heuristic interval derived from registration residual crosses the illustrative limit. Replaying exhaustive saved results retained 59/160 candidate measurements. Position flags changed from 38 within and 21 deviation to 5 within, 41 uncertain and 13 deviation. This measures the change in how borderline candidates are classified. It does not establish geometric accuracy. The closed-contour synthetic replay returned candidates for 6/16 dark holes and 1/16 rimmed holes, and none for 16 displaced cases. Standalone contour matching remains insufficient for those cases. The calibrated 3D design retains its physical capture and tolerance requirements.

**Backend and persistence.** The worker reuses one extracted dataset for inspection, geometry and originals. New runs persist per-stage image counts, stage timestamps and completed stage durations. Failed submissions reach a terminal state. Adaptive can operate without a shadow bundle. The catalog migration adds a progress table, preserving existing reports and reviews. The isolated smoke reopened all six saved legacy runs and their image reports from a copied catalog, registered the actual dataset, completed a fresh five-image CUDA job through geometry and persistence, checked PNGs and traces, and resolved the cited API evidence.

## Technical handoff · Milestones 7–8

The upcoming workstation can consume the additive `RunRecord.progress` object, the image trace with `transitions`, the geometry screen fields and `REVIEW_UNCERTAIN` flag, and Copilot's optional `context`, citation URLs and local readiness response. Older saved runs have null progress and may carry an earlier trace or geometry schema. The Windows quick start, API guide and design documents describe the available backend. The comprehensive frontend redesign and its final screenshot-based submission package are tracked separately.

The final Windows run passed 109 Python tests with three existing warnings, seven frontend tests, TypeScript checking and `pip check`. The final documentation corpus also returned four offline passages and one grounded local Ollama excerpt for the calibration question. The single final-corpus local request took 4.69 s.

Local verification artifacts are in ignored `outputs/v2-m3/`, `outputs/v2-m5/` and `outputs/v2-technical/`. Use the original ZIP, existing cached checkpoints, the [adaptive CLI example](phase5-agent.md), the [geometry replay command](phase6-geometry.md) and the copied-catalog procedure in the [API guide](phase7-api.md) to reproduce the checks.

Independent labels, perspective-diverse captures, traceable physical calibration, repeated device benchmarks and the earlier dependency advisory triage remain open. Production model thresholds and the offline learned policy still require independent evidence.

## 8 December 2026 · Workstation release

The redesign connects all nine modules to the local API. The Inspection Studio links two image viewers, projected selections, inventory filters and per-component evidence. Geometry uses saved overlay and screening data. Agent observability shows recorded LangGraph phases and tool attempts. Research separates reviewed and synthetic sets. Copilot supports scoped conversational history, citations and both retrieval modes. The revised operations views support dataset registration, run submission, comparison and runtime diagnosis.

The isolated catalog retained the saved adaptive run `298bcac7`. A fresh exhaustive CUDA run `c3f27fca` and a browser-submitted classical run `2d9dd1bd` each completed five images. Both produced four missing predictions. Exhaustive recorded 59 present, 1 anomalous, 74 uncertain and 22 not visible. Classical recorded 60 present, 74 uncertain and 22 not visible. The inspection stage recorded 60.30 s for exhaustive and 18.40 s for classical. The profiles perform different workloads and these single-run observations do not establish a speed or accuracy change.

Ten frontend tests, strict type checking, the production build, the smoke check of fifteen images and 480 component records, and 109 backend tests passed. The backend run printed three existing warnings. Browser checks covered the image controls, search and selection, review persistence, recorded agent visualization, charts, mobile layout, offline recovery and the local Copilot model. Screenshots of all nine modules were captured from the production build and kept outside Git. See the [workstation guide](phase8-workstation.md).

## Milestone status

| Milestone | Status |
| --- | --- |
| 0 · Audit, baseline and roadmap | Complete |
| 1 · Registration and component identity | Complete |
| 2 · ML, vision and fusion | Complete |
| 3 · Inspection supervisor | Complete |
| 4 · Grounded Copilot | Complete |
| 5 · Geometry, backend and performance | Complete for the local prototype |
| 6 · Workstation implementation | Complete for the local prototype |
| 7 · Research validation and release verification | Backend and workstation validation complete for the documented datasets |
| 8 · Documentation and submission preparation | Technical handoff and workstation screenshots complete. Final submission packaging remains separate. |

## 8 December 2026 · Final release review

The [release review](v2-release-review.md) records assignment compliance, the Version 1 comparison, fresh adaptive CUDA evidence and recruitment readiness. Fixed the structured Copilot query for negated presence and added its regression test. The remaining Python advisories and metrology evidence are deployment limitations.
