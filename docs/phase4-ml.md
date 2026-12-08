# Phase 4 — Synthetic fastener evidence experiments

This guide describes the original generator and training command. The [Milestone 2 results and commands](v2-progress.md#8-december-2026--milestone-2) cover the provenance-locked ablations, held-out stress cases and report replay. Use the locked evaluator for comparisons on the new stress set.

Run from the existing project root and Python 3.12 virtual environment. Install `requirements-ml.txt` after Phase 3. The classical experiment does not need CUDA. Neural features optionally reuse the Phase 2 model cache; no images are sent to a remote service.

## Workflow (PowerShell)

```powershell
$Dataset = '.\datasets\AI_sample_CAD-20261205T122914Z-1-001.zip'
python -m research.phase4 prepare $Dataset --source 'AI_sample_CAD=BG_00.png' --source 'AI_sample_CAD/TestCase2=BG_00.png' --out '.\outputs\phase4_review'
```

Inspect the paired CAD and real crops under `phase4_review/review`. Edit `sources.csv`: mark `approved` as `YES` only for a confirmed present fastener; use `NO` for rejected ones. PENDING is the default. Do not change source identifiers. The prepare command will not overwrite a review manifest.

```powershell
python -m research.phase4 generate $Dataset --manifest '.\outputs\phase4_review\sources.csv' --out '.\outputs\phase4_synthetic' --repeats 1 --seed 42 --provisional
python -m research.phase4 train '.\outputs\phase4_synthetic\features.csv' --out '.\outputs\phase4_ml'
python -m research.phase4 score '.\outputs\inspection_fused\assembly_02\BG_00\components.csv' --model '.\outputs\phase4_ml\logistic.joblib' --out '.\outputs\phase4_ml\shadow_case2.csv'
```

`--provisional` accepts baseline-present PENDING candidates, not explicitly rejected ones. Omit it to use only manually approved sources. At least two assembly groups must remain. Use a fresh output directory for generation. One repeat produces 10 scenarios per source, including one original. Four repeats produce 37 per source. Each crop is saved with its expected and synthetic masks and reproducible parameters. These crops and reports contain confidential dataset-derived material: keep them local and out of Git.

Optional neural feature experiment:

```powershell
python -m research.phase4 generate $Dataset --manifest '.\outputs\phase4_review\sources.csv' --out '.\outputs\phase4_synthetic_dino' --repeats 1 --seed 42 --provisional --vision dino --device cuda --offline
python -m research.phase4 train '.\outputs\phase4_synthetic_dino\features.csv' --out '.\outputs\phase4_ml_dino'
```

Use `--vision dino-sam` and a different output directory to additionally extract SAM evidence. Neural checkpoint execution was not tested in the Phase 4 build environment; the user's Phase 2 GPU verification succeeded previously. The exact neural experiment may be slower and its metrics are unknown.

## Scope and validity

This is crop-level synthetic research, not full-image simulation. Source masks are projected CAD approximations, not independently annotated physical masks. Inpainting, darkened holes and affine paste operations can create unrealistic artefacts. The observed synthetic mask records the edit, not verified real segmentation. Binary labels are defined by transformations; displaced, resized, rotated and occluded examples are excluded from binary training. The local rule comparator uses frozen source-peer context, not a rerun of the entire image. Its selective accuracy and coverage must be interpreted jointly. Only inspectable fastener crops are sampled, so 100% classifier coverage on the eligible binary subset does not equal full assembly coverage. Feature selection is based on available columns; missing features are imputed inside each fold. Preprocessing and estimator fitting happen inside each leave-one-assembly-out fold. The saved final models are refitted on all eligible examples and have no independent test set. No model is deployed automatically. Shadow scoring only reads an existing report and writes a separate CSV. Scores are uncalibrated; never load untrusted joblib files. Real-image ground truth, full-image robustness and calibrated decision thresholds remain outstanding.

## Reproduced experiment

CPU classical features, seed 42, one repeat, provisional source approval: 18 candidates, 16 used, 160 synthetic scenarios (64 present, 32 missing, 64 excluded). 96 binary examples from two assemblies (72 and 24). Logistic missing F1 0.750 / 0.667, Random Forest 0.651 / 0.462, XGBoost 0.619 / 0.571. These are synthetic-only exploratory results. All 43 tests passed in the build environment; Windows verification is outstanding. See `metrics.csv`, `evaluation.json`, `predictions.csv`, `feature_importance.csv`, confusion PNGs and locally trained `.joblib` models.
