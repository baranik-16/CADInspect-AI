# System architecture (proposed)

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

Phase 0 implements input discovery, mask decoding, geometry inventory, diagnostic differences and stencil visualization only. Everything downstream is proposed, not implemented yet.
