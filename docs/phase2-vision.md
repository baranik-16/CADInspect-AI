# Phase 2: pretrained vision evidence

DINOv2 Small (facebook/dinov2-small) extracts spatial patch embeddings from padded local crops. The entire crop is resized to a multiple of 14, with upsampling capped at roughly 3x. Mask-area weighting and valid-pixel gating are used for aligned cosine similarity and a bounded 3x3 patch-neighborhood comparison. The latter is not a one-to-one correspondence or a displacement measurement. CAD features are cached in memory (128 entries). The heatmap represents aligned feature distance, not a defect probability.

Optional original SAM ViT-B (facebook/sam-vit-base) predicts three masks from a CAD-derived bounding box on the physical crop. Candidate selection uses expected-mask overlap and model-predicted mask quality. This deliberately biases selection toward the expected geometry; neither IoU nor predicted quality proves that the component exists. Candidate coordinates are in original physical-image pixels. Geometry is provisional until candidate identity is verified. SAM 2 is not required.

Phase 2 is evidence-only: Phase 1 decisions are unchanged, including uncertainty and quality gates. No unvalidated neural thresholds promote or reject components. Phase 3 will compare evidence against manually reviewed labels and implement fusion and assignment. No ground-truth metrics or neural accuracy claims are available yet.

## Windows setup

Use Python 3.12. Install the PyTorch 2.8 CUDA 12.8 wheel pair for the previously verified RTX 4050 driver, or the CPU wheel pair. Then install requirements-vision.txt. The first model load downloads public weights; local images are never sent to an inference service. Subsequent --offline runs use cached files. Use distinct output directories for each configuration.

```powershell
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-vision.txt
python scripts/verify_gpu.py
python -m scripts.smoke_vision --device cuda
python -m scripts.smoke_vision --device cuda --sam
python -m pytest -q
python -m backend.inspection.cli '.\datasets\AI_sample_CAD-20261205T122914Z-1-001.zip' --vision dino --device cuda --out '.\outputs\inspection_dino'
python -m backend.inspection.cli '.\datasets\AI_sample_CAD-20261205T122914Z-1-001.zip' --vision dino-sam --device cuda --out '.\outputs\inspection_hybrid_evidence'
```

CPU fallback: replace cu128 index suffix with cpu and use --device cpu. The --vision off default preserves the Phase 1 CLI. Requested model-loading or inference failure returns an error rather than silently reporting successful deep inference; rerun with --vision dino or --vision off if necessary.

## Verification scope

Core and model-independent tests, including fake-model contract tests, were executed locally in a Linux container. The container has CPU PyTorch but no Transformers installation or pretrained weights; dependency installation could not resolve the requested package. Actual checkpoint inference and Windows CUDA execution must be verified using the smoke test and dataset CLI. No neural inference results are fabricated.
