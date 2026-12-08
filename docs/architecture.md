# System architecture

```mermaid
flowchart TD
 A[CAD + mask + JSON] --> B[Validated inventory]
 R[Physical image] --> C[Registration and quality gates]
 B --> C
 C --> D[Component ROIs]
 D --> E[Classical structural evidence]
 D --> F[Pretrained dense visual features]
 D --> G[Prompted segmentation candidates]
 E --> H[Candidate assignment and fusion]
 F --> H
 G --> H
 H --> I{Evidence sufficient?}
 I -->|No| J[Bounded adaptive verification]
 J --> H
 I -->|Yes or budget exhausted| K[Present, missing or review]
 K --> L[Overlays and evidence store]
 L --> M[API and workstation]
 L --> N[Optional retrieval-grounded copilot]
```

CAD-only mode must not rely on a known-good photograph. Reference-assisted mode can add registered physical-image comparisons if the reference has been independently verified. Candidate detection should distinguish holes and real fastener heads by structural evidence; a model-generated mask alone is not proof of presence. Separate visibility, presence, anomaly and geometry states. Use spatial candidate assignment with unmatched options for repeated components, and preserve provenance for each score. Inspect uncertain regions with bounded retries; never allow the language model to override visual evidence.

The local implementation includes dataset validation, bounded CAD-to-photo registration, structural inspection, cached neural evidence, budgeted verification and guarded fusion. FastAPI stores run progress, reports and human reviews in SQLite. PNGs stay in run folders. The read-only Copilot uses scoped SQLite queries and project documents. Its optional local model selects cited excerpts.

The API persists additive progress, trace, geometry and Copilot fields. The workstation reads saved runs through the same API and keeps the current run, image and expected stencil as navigation context. Human reviews append to SQLite apart from machine decisions. Copilot routes numeric inspection questions to structured records. For documentary questions, lexical and latent semantic retrieval provides the cited text, and the optional local model selects exact excerpts. Retrieval remains available when the model is unavailable.

Geometry reuses the inspection registration and withholds measurements when candidate support or correspondence is insufficient. The separate calibrated 3D design is described in [dimensional inspection](dimensional-inspection.md). See the [Version 2 release review](v2-release-review.md) for verified behavior and deployment limits.
