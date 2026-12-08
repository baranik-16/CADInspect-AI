# CADInspect AI 2.0 implementation roadmap

This roadmap starts from the [Version 1 audit](v2-audit.md). The first implementation gate is the assignment's component-presence workflow with traceable evidence. The visual inspection studio has the highest presentation priority. Its navigation, layouts and interaction design can be planned early, while transform-aware overlays depend on a stable backend projection contract.

## Architecture decisions

- Retain Python/OpenCV, FastAPI, SQLite and Next.js. Keep the current CLI, profiles and report formats working. Add optional versioned report fields and readers for historical records. Introduce SQLite migrations only when a schema change warrants one, with upgrade and reopen tests against a copy of existing history.
- Put registration, projection, candidate association and result semantics in the inspection engine. A shared registration result should carry the input coordinate frames, forward and inverse transforms, anchor support, residual, rejection reason and revision. The overlay renderer, geometry and API should reuse that result. A rejected registration gates any dependent decisions.
- Maintain distinct records for the expected stencil identity, an observed candidate, evidence measurements, the machine decision and the human disposition. A candidate can be unmatched, ambiguous or unsuitable for geometry. Reviews remain append-only. Persist enough evidence to reconstruct the decision and disclose its assumptions.
- Keep the classical profile usable on CPU without model services. The adaptive supervisor can acquire more evidence within its configured budget. Evidence rules own classifications. Copilot reads structured records and technical documentation from local services. Use the current cached models until a comparison demonstrates value for the target hardware.
- Keep a single local inference worker as the default. Measure before changing concurrency. Return work actually completed, including image counts and stage durations. Version persisted contracts before building advanced frontend views against them.

```mermaid
flowchart LR
    Inputs[Photo, CAD, stencil, mapping] --> Register[Validated identity and registration]
    Register --> Evidence[Classical evidence and candidate association]
    Evidence --> Verify[Budgeted verification when needed]
    Evidence --> Decision[Guarded component decision]
    Verify --> Decision
    Decision --> Report[Versioned inspection record]
    Decision --> Geometry[Provisional image-space geometry]
    Geometry --> Report
    Report --> API[FastAPI, SQLite and local artifacts]
    API --> UI[Inspection studio and review]
    API --> Facts[Scoped structured evidence]
    Docs[Local technical documents] --> Copilot[Grounded Copilot]
    Facts --> Copilot
    Copilot --> UI
```

## Milestones and exit criteria

| Milestone | Objective and planned code | Exit evidence |
| --- | --- | --- |
| 0 · Audit and design | Record the baseline in `docs/v2-audit.md`, this roadmap and `docs/v2-progress.md`. Review both assemblies, saved UI workflows, experimental comparators and environment. | Regression and build results, real-record browser evidence, documented gaps, prioritised implementation plan and a verified documentation diff. |
| 1 · Registration and identity | Update `backend/inspection/ingestion/`, `registration/`, `components/`, `detectors/classical_cv.py`, `pipeline.py` and `visualization/overlays.py`. Start with shared identity/path validation, versioned transform and acceptance quality. Add bounded candidate evidence for fragmented or repeated regions and dark holes. Bring forward urgent dependency fixes justified by audit triage. | Reproduce Version 1 identity and translation on baseline fixture and records. Validate bounded transformations, unsuitable anchors and collisions. Process all 160 supplied component-image records with explicit uncertainty and visibility. Validate that expected locations align in both images and that any worse decisive false-present cases are accounted for. |
| 2 · ML/DL and fusion | Work in `detectors/vision.py`, `fusion/`, `research/phase4.py` and `configs/`. Lock split and source provenance, strengthen negative controls, and ablate assignment, head-versus-hole evidence, classical ML, DINO and SAM. A new embedding or checkpoint must fit the GPU/CPU constraints and prove its effect on evidence or cost. | Compare paired predictions, precision, recall, missing F1, false-present counts and coverage on identical splits. Record group identities, test isolation, thresholds, seeds, model revisions and runtime. Keep any poorly supported classifier shadow-only. |
| 3 · Inspection supervisor | Work in `backend/inspection/agents/supervisor.py` and its report/trace contracts. Define typed per-component evidence state and capability-aware acquisition. Route assess, acquire, verify, replan and terminate with bounded retries and explicit human escalation. Preserve trace compatibility. | Fixed fixtures cover conflict, absent checkpoints, failure, duplicate requests, budget exhaustion, fallback, successful resolution and review. Record why each real operation ran, elapsed time, outcome and remaining budget. Compare compute and coverage to the current queue. |
| 4 · Grounded Copilot | Work in `backend/copilot/service.py`, API contracts and `frontend/app/copilot.tsx`. Keep exact scoped queries, add metadata-aware retrieval and a small relevance evaluation set, then assess optional local semantic retrieval. Use bounded conversation state with explicit run, image and component scope. Validate selected sources and numeric claims before returning an answer. | Demonstrate exact counts, scope isolation, source navigation, model unavailable/invalid fallback, and insufficient evidence. Measure offline and local retrieval/response latency and citation correctness. Add streaming only where it improves perceived latency without showing unvalidated claims. |
| 5 · Geometry, service and performance | Work in `research/phase6.py`, `backend/api/` and the pipeline. Use the same registration and trustworthy candidate association for geometry, add an observed/expected contour and vector, and store screening provenance. Improve actual stage and image progress, recovery, artifact reuse and read contracts. Update `docs/dimensional-inspection.md` and Phase 6 architecture. | Check pose and size disturbances, missing/occluded/wrong-neighbor candidates, history migrations and run/retry lifecycle. Measure cold and warm profiles, CPU/GPU memory and artifact volume. Document calibrated 3D pipeline, uncertainty, gauges and tolerance-decision design for assignment 2. |
| 6 · Workstation redesign | Split `frontend/app/page.tsx` by module, share typed data hooks and consolidate design tokens in `globals.css`. Deliver the studio first, then overview, geometry, agent activity, research, Copilot, datasets/history and diagnostics. | Actual records from both test cases display correctly with stable scope. Verify keyboard selection and panning, visible focus, linked zoom, overlay controls, evidence browsing, exports, responsive layout and reachable loading/empty/error states. Record visual checks and build/type/test outcomes. |
| 7 · Research validation and release verification | Expand repeatable, local scripts and focused regression/browser tests. Run paired Version 1 versus Version 2 evaluations, including coverage and failure breakdowns, and archive raw outputs privately. Review RL with fixed folds and simple policy baselines if the data support it. | Both assignment paths demonstrated. Publish only supported metrics with denominators, test commands, version/dataset provenance, independent-data limitations and intervals when justified. Record negative or inconclusive results, dependency advisory status and clean Windows install results if performed. |
| 8 · Documentation and interview/submission package | Synchronise README and architecture/phase docs with the implemented system. Prepare Windows setup and a capture guide for a concise landscape PDF of authentic screens. Prioritise the two assignment cases, detailed missing evidence, provisional 2D geometry and the proposed 3D design. Include trace, measured evaluation and cited Copilot after the assignment workflow. | Review the final scope and Git diff, verify each screenshot against an actual local result, and add one explanatory sentence per screenshot. Keep the reviewable work on `upgrade/v2`; merge into `main` only after approval. |

## Interface direction

- **Inspection studio.** Use a compact run/image context bar, two large linked viewports, and an adjacent component and evidence area. Let users select a stencil region in either viewport or focus its component row. Keep selected status, decision reason and relevant diagnostic crops within the same view on desktop. Stack controls and open evidence in an accessible drawer on narrow layouts. Offer fit, fullscreen, annotation controls and PNG export. A comparison slider is appropriate only when both images share the same projected frame.
- **Visual language.** Retain the graphite and cyan direction from the existing app. Use one readable text hierarchy, tabular numerals for measurements, clear action names and status labels paired with color. Distinguish the projected expected outline, the observed-candidate outline and the selected region with labels and line treatments. Keep the main navigation compact and use the full available width for the inspection canvas.
- **Overview, history and dataset setup.** Surface the selected run with actual counts, decisive-coverage denominator, review workload and a quick route to results. Bring run lifecycle and profile availability next to setup, and provide run comparison using a common dataset and photo scope.
- **Geometry, trace and research.** Make geometry selectable from a component and give each flag a plain-language reason. Render an agent transition view only from persisted events. Give research results explicit units, sample sizes, filtering, correctly formatted values and access to raw rows.
- **Copilot.** Keep the active run and image visible throughout a conversation. Link citations to inspectable evidence and show operational model readiness, elapsed loading state and fallback details.

## Evaluation rules

Preserve the current historical outputs and create paired, versioned manifests for new trials. Record Git commit, dataset hash, source grouping and label provenance, profile/configuration, model revision, tool availability, actual device, run order and cold/warm definition. Record run wall-clock time, per-stage and per-tool timing, peak host/GPU memory and artifact bytes with comparable settings. Use fixed or seeded perturbations for alignment, lighting, blur, empty-hole and repeated-fastener evaluations.

Report categorical visibility, missing recall including abstentions, false-present and false-missing counts, coverage with its denominator and review volume. Include candidates on absent and occluded negatives in geometry reports and give candidate-conditioned errors their coverage. Keep known development data available for regression. New independent data and reviewed labels are required before claiming generalisation or fitting deployable confidence thresholds. Require traceable calibration, engineering tolerances and an uncertainty study for claims about physical dimensions.

Keep incremental changes reviewable on `upgrade/v2`. For each milestone, record planned files, commands and actual results in [v2-progress.md](v2-progress.md) before committing the corresponding validated changes. Keep supplied photos, stencil masks, mappings, output databases, credentials and model weights out of Git.
