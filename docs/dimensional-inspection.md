# Problem statement 2 — proposed architecture

## 2D prototype

Register the CAD projection to the physical image using stable structural anchors and estimate residual alignment uncertainty. Detect and validate actual component candidates, then perform one-to-one matching. For observable components with comparable viewing geometry, compute centroid displacement, orientation (when identifiable), observed/expected contour overlap and apparent dimensions. Report pixels and relative deviation, with configurable illustrative thresholds. If a part is occluded, unresolved or projection geometry differs, return review instead of a fabricated measurement.

## Calibrated 3D production architecture

```mermaid
flowchart TD
 A[STEP or native CAD with dimensions and tolerances] --> D[CAD reference geometry]
 B[Calibrated multi-view RGB or depth capture] --> C[Pose estimation and reconstruction]
 C --> E[Global registration and ICP refinement]
 D --> E
 E --> F[Component correspondence and metrology]
 F --> G[Uncertainty and tolerance evaluation]
 G --> H[Pass, fail or review plus deviation map]
```

1. Ingest CAD geometry, engineering datum definitions, nominal dimensions and tolerances; maintain units and revisions.
2. Capture calibrated RGB/stereo/depth or structured-light measurements. Establish camera intrinsics, extrinsics, distortion correction and traceable scale.
3. Estimate pose (PnP where 3D-to-2D correspondences exist) and reconstruct a point cloud with coverage checks.
4. Register observed geometry to CAD using appropriate coarse alignment and ICP refinement; preserve datum alignment and avoid fitting away true deviations.
5. Associate parts and measure surface distance, diameter, thickness, position and orientation from suitable geometry.
6. Propagate sensor, calibration and registration uncertainties into the measurements. Compare against supplied engineering tolerances using a documented decision rule and review ambiguous results.
7. Store measurements, calibration provenance, deviation maps and final inspection evidence.

The supplied data contains only rendered CAD views and physical photographs, not full 3D geometry, scale calibration or engineering tolerance specifications. Accurate millimetre-level measurements cannot be established from this data alone. This document is an architecture, not a completed 3D implementation.
