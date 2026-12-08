# CADInspect AI 2.0 release review

8 December 2026 · `upgrade/v2` · Windows, local trusted-input demonstration

**Decision.** Ready for recruitment submission as a source-code project and local demonstration with the authorised assignment ZIP. Both assignment deliverables are covered. Public hosting, third-party uploads and production metrology remain outside the verified release boundary.

## Original assignment compliance

| Requirement | Verification |
| --- | --- |
| Working component inspection from the photo, CAD image, stencil and JSON mapping | The supplied ZIP contains two assemblies and five photos. All three tested profiles returned 32 unique expected IDs per photo. The inventory, JSON and image overlays preserve stencil identity. |
| Visual highlights | On the saved exhaustive run, a pixel check found the expected green or red annotation color inside the original-frame report regions for every present or missing row with a projected box, in both images across all five photos. Browser selection showed paired highlights on both assembly cases. On the first assembly, image 0002 predicted missing IDs 10 and 24. On the second assembly, image 0005 predicted missing IDs 30 and 31. The photograph shows expected CAD locations and available local candidate crops. |
| Uncertain and hidden states | The fresh adaptive run returned 79 uncertain and 22 not-visible statuses separately from four missing statuses. Registration failure withholds dependent physical projections. Fragmentation, low support and ambiguous repeated parts can lead to review. |
| Architecture for dimensional inspection | The [3D design](dimensional-inspection.md) covers CAD datums and tolerance inputs, calibrated multi-view/depth capture, PnP and 3D registration, identity, measurement uncertainty and tolerance decisions. The implemented 2D screen records pixel displacement, relative size, overlap and an illustrative interval. |

Source review followed the ingestion, registration, structural detector, neural evidence, assignment, decision and rendering paths. It found no inspection prediction keyed by the supplied filenames, case names or stencil IDs. Copilot retains a case-name scope warning for Test Case 2. This warning only rejects a mismatched question. It supplies no inspection labels. Expected identity comes from the stencil and mapping. Observed proposals use spatial gates, one-to-one association with unmatched options and abstention when identity is ambiguous.

## Version 1 comparison

| Area | Version 1, `v1.0.0` at `991b59c` | Verified Version 2 |
| --- | --- | --- |
| Registration and correspondence | Identity and translation path, earlier candidate assignment | Bounded in-plane similarity, bidirectional transforms, spatial and ambiguity gates, frame-specific regions. In the paired probe, translation success within 4 px corner RMS increased from 1/5 to 5/5. Reduced-scale rotation went from 0/5 to 4/5. Enlarged rotation remained 0/5 at the target error. |
| Detection and fusion | Structural and optional neural profiles | Paired classical and fused runs changed 0/160 decisions in each profile on the supplied photos. Guarded assignment and head-versus-hole checks protect abstention on ambiguous evidence. One controlled bright-rimmed dark-hole fixture changed from present to abstained. |
| Agent | Budgeted evidence queue | LangGraph plans from measured evidence and verifies each attempt before replanning. A paired predecessor used 54 attempts. The fresh Version 2 adaptive run used 53, with 16 multiscale, 32 DINO and 5 SAM attempts. All image budgets and recorded step/verification pairs checked out. Timing does not establish a speedup. |
| Geometry | Provisional candidate measurements | 59/160 provisional exhaustive measurements persisted (53 first assembly, six second). Borderline results can enter uncertainty. A matched replay moved position outcomes from 38 within and 21 deviation to five within, 41 uncertain and 13 deviation. This is a screening-policy change. |
| Copilot and workstation | Sparse document search, earlier workstation | Structured scoped facts and relative citation URLs, lexical and latent semantic document retrieval, validated local excerpt selection and offline fallback. Linked studio, evidence detail, append-only reviews, stage progress and nine live modules. Historical image/report contracts remain readable. |

## Actual evaluation results

The release reran adaptive CUDA (`a476d812`) with cached checkpoints and used the unchanged saved exhaustive (`c3f27fca`) and classical (`2d9dd1bd`) runs. The inspected ZIP hash matched all 160 records in the existing development label manifest. The binary reviewed subset has 56 present and four missing labels. Another 78 are unsure and 22 are not visible.

| Profile | Present / missing / anomalous / uncertain / not visible | Decisive on 60 labelled rows | Labelled missing |
| --- | --- | --- | --- |
| Classical | 60 / 4 / 0 / 74 / 22 | 59/60 | 4/4 |
| Exhaustive | 59 / 4 / 1 / 74 / 22 | 59/60 | 4/4 |
| Fresh adaptive | 55 / 4 / 0 / 79 / 22 | 55/60 | 4/4 |

The reviewed-subset comparison found zero false-present and zero false-missing predictions across those 60 labelled records, with the abstentions shown above. The four positive examples yield missing F1 of 1.000 on that subset only. The release run recorded a 27.45 s inspection stage for adaptive. Cache and machine-load conditions were uncontrolled.

The locked synthetic evaluation used 192 cases from 16 provisional source components and two assembly-held-out folds. Source descendants stayed grouped, preprocessing and fitting were performed within training folds, and stress cases stayed out of training. The pooled standard subset has 96 cases. Classical logistic missing F1 was 0.734, classical with DINO 0.510, classical with SAM 0.686 and classical with DINO and SAM 0.551. SAM helped on the 32 synthetic stress cases but did not justify a default change. The original historical ML result used another protocol, so it is not directly comparable. DINOv2 provides local dense descriptors, SAM proposes candidate masks, and a mask alone does not establish presence. Synthetic controls, repeatedly used source photos, two assemblies and limited reviewer independence restrict generalisation. The experimental classifier remains shadow-only, the learned acquisition policy remains offline, and geometry contour-only failures are retained in the [progress record](v2-progress.md).

## Release checks

- Python regression **110 passed** with three existing warnings. `python -m pip check` reported no broken requirements. Frontend **10 passed**, TypeScript and the Next.js production build passed.
- Browser automation opened all nine modules on the production build. It verified both assembly selections, missing status filters, linked projected overlays and zoom/Fit. Geometry, agent events, charts and the saved catalog rendered. The previous unchanged frontend validation also exercised review persistence, mobile layout, annotated PNG export and API recovery.
- The API smoke reopened four completed runs with 20 images and 640 component rows, checked report totals and component detail, and fetched PNGs with the expected CORS response. The isolated catalog survived a service restart.
- Copilot returned the exact two missing predictions from image 0005 for “not present”, refused the same case when scoped to image 0002, and resolved structured evidence URLs over HTTP. The local Ollama answer quoted a retrieved passage, and the automated unavailable-model test exercised offline fallback.
- `npm audit --json` returned zero findings. `pip-audit` reported 102 entries across six installed packages (91 distinct per-package advisory IDs). Raw scan output is private under ignored `outputs/v2-release-python-audit.json`. The package counts before deduplication were Pillow 42, filelock 30, Transformers 13, Starlette 10, setuptools five and pytest two. The CUDA builds of torch and torchvision were skipped by the scanner. `pip check` covers package metadata compatibility.
- Reviewed the Version 2 Git history and added lines for private inputs, generated artifacts, weights, environment files, common credential patterns and file sizes. No matching credentials, private datasets or generated outputs were found in these changes. Large-file review found only source and documentation in the examined diff.

## Limitations and remaining blockers

- **External deployment:** Resolve advisory applicability and verify patched compatible versions before accepting untrusted ZIPs or checkpoint files. Image decoding, ASGI request handling and local model loading deserve priority. A clean Windows install and coverage of the CUDA wheels were not verified during this release review. The demonstrated setup uses the existing Windows environment on loopback with authorised data and trusted cached checkpoints.
- **Production inspection:** Independent blinded labels, more assemblies and perspective-diverse captures are required for generalisation or reliability claims. Current uncertain and hidden cases require review.
- **Calibrated metrology:** Native CAD geometry, traceable scale, capture hardware, engineering tolerances and a measurement uncertainty study are required to validate physical dimensional measurements.

The release branch preserves the Version 1 reference and the original catalog. Keep screenshots, annotated photos and the input ZIP within authorised channels.
