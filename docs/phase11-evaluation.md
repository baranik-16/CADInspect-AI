# Final validation and release checklist

## Independent visual review

Use `python -m research.phase11 prepare DATASET.zip --out outputs/phase11_review`. The sheet includes every mapped component for every image, with all labels PENDING. The cropped CAD and real views contain expected rectangles only, not prediction overlays. These are projected coordinates, not verified observed boundaries. Examine the original full image as well, especially for fragmented regions or displacement. If identity or presence cannot be established, use UNSURE; use NOT_VISIBLE when the expected part cannot be seen in this viewpoint. Record PRESENT or MISSING only when directly supported by the image. Add reviewer and note to every non-pending row. Do not use the earlier predictions as labels. A second reviewer is desirable; the prior developer exposure to predictions means this review is not a fully blinded external study.

Preserve the manifest and identity columns. Evaluate with the same original ZIP and one or more `--reports` directories from actual CLI inspection runs. The evaluator checks dataset SHA-256 against the review manifest, and exact report keys against the review inventory; it cannot cryptographically verify provenance of historical CLI reports. Confirm all reports were generated from this exact ZIP. It rejects duplicate or incomplete report keys and refuses to evaluate without binary labels. Review output is private, and belongs under ignored `outputs/`.

Metrics: report binary-labelled sample count, excluded pending/unsure/not-visible counts, abstentions, decisive accuracy, missing precision, recall, F1 and false-present rate. Missing ground-truth records receiving abstentions still count against missing recall. Undefined denominators are blank in CSV. Results on this small, already-used development dataset are descriptive, not independent generalisation accuracy. Do not tune thresholds against these labels and call subsequent results held-out validation. Report partial label coverage transparently.

## Repeated timing

Run the same CLI profiles with the same ZIP, device, offline checkpoints, configuration and reference settings. Use separate output directories per trial. Alternate profile order across three trials and measure wall time including loading and saving, keeping the laptop plugged in and other GPU workloads stopped. Record median and individual trial times; do not confuse operation costs with seconds. A fresh-process benchmark is not a warm-cache service benchmark.

## Release gates

Run Python regression tests, npm test, npm run typecheck, npm run build, npm run smoke, npm audit. Capture installed Python and npm versions, exact dependency lock, device and model revisions. Keep the patched PostCSS override and local package-lock.json. Do not include `.venv`, node_modules, .next, .env.local, datasets, outputs, model weights, database files or private review crops in a public source archive. Share original data and generated overlays only with the assignment owner if authorised. No public deployment: local unauthenticated single-user server.

## Evidence and limitations

Problem 1 uses CAD stencil identity, structural evidence and guarded optional neural verification to flag present and missing expected locations. Uncertain and hidden records remain explicit, so exhaustive binary decisions are not guaranteed. Problem 2 is addressed by image-space candidate screening and the proposed calibrated 3D architecture in phase6-geometry.md. Candidate geometry is not physical identity verification or calibrated dimensional measurement. Q-learning remains offline research: it did not outperform the seven-feature classical classifier on the supplied synthetic evaluation. Local LLM is an optional passage selector, not an inspection decision maker.
