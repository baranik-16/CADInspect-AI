# Phase 1: Structural inspection baseline

This page records the Version 1 baseline. See the [Milestone 1 results](v2-progress.md#8-december-2026--milestone-1) for the current registration, correspondence and uncertainty changes.

## Pipeline

The Phase 0 inventory is retained. For near-aligned images, a downscaled exterior silhouette is compared with physical-image edges via a distance transform. Identity is preferred when global and sector coverage pass; otherwise a bounded translation search is attempted. Mask transformations use nearest-neighbour interpolation. This is not full pose estimation; rotation, scale and perspective corrections are not implemented. Exterior edge proximity can be fooled by background edges and is not calibrated registration uncertainty.

Each projected component is analysed within its largest connected region. Regions with fewer than 100 source pixels, a dominant fraction below 0.60, a coherent width/height below 12 pixels or insufficient opaque pixels are reviewed. All listed components are retained in reports. Interior intensity range is p90-p10 after erosion; contrast is measured relative to a surrounding ring. Edge support is the fraction of expected boundary pixels near real Canny edges. The reference mode uses phase correlation with a residual check, then computes opaque-overlap RGB MAE and changed-pixel fraction.

For fasteners, presence requires edge support, texture and highlight evidence. Absence requires either a flat region lacking edges or a darker low-texture recessed region relative to at least two same-family peers with positive evidence. Peers are grouped by normalized component name (instance suffix removed), with a size compatibility check. A hole-like pattern is not guaranteed to be a hole under all lighting conditions. Structure uses boundary support. Reference changes flag anomalies but never independently imply absence. No image filenames or specific stencil IDs are used for classification.

All thresholds are heuristic, developed while inspecting the supplied cases. `configs/phase1.json` records the configurable decision thresholds. Other quality parameters are documented in the source. None of these are learned probabilities. Reference evidence requires an operator-selected reference. Real overlays show expected/projected regions rather than independently measured masks. Location and dimension remain NOT_MEASURED. No external API or model is required.

## Evaluation and limitations

Executed on the supplied five physical images, in both CAD-only and reference-assisted configurations. CAD-only predicted missing IDs 10 and 24 for Case 1 TestImage, and 30 and 31 for Case 2. The reference-assisted run additionally flagged IDs 10 and 24 as anomalous in TestImage2 and ID 25 in TestImage3. The apparent reference image was not independently certified as good. Predictions are not ground truth. The rules were developed on the supplied examples, so this is an exploratory demonstration, not held-out performance. No accuracy, precision or recall is claimed.

The baseline abstains frequently: across the five images 74/160 records are uncertain, 22/160 are not visible, 60/160 are present and 4/160 are missing in CAD-only mode. It cannot reliably separate all lighting effects, occlusion, actual removal, wrong parts and displacements. Fragmented masks may contain legitimate partially visible geometry; the conservative gate intentionally trades coverage for fewer unsupported classifications. Same-family peers can all be missing or defective, and are not a certified normal reference. Large structures can pass on matching edges even when the underlying component identity is ambiguous. CAD-only does not detect all appearance anomalies. The supplied scenes have the same pixel grid; inputs with different sizes are rejected. No physical calibration is available. Phase 2 should add deep local matching and observed candidate segmentation; then compare coverage and errors using verified annotations and held-out data where possible.

## Testing

The original eight Phase 0 tests plus eleven Phase 1 tests cover decisions, visibility, peer matching, blank/translated registration, stencil preservation, fragmented regions, transparency, reference registration and a synthetic end-to-end pipeline. Test runs in the authoring Linux environment passed 19/19. Phase 1 must still be validated on the user's Windows environment. Tests establish software behavior, not field detection accuracy.
