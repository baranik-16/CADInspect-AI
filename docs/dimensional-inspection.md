# Problem statement 2 — dimensional inspection

## 2D prototype

The implemented screen uses the stored CAD-to-photo registration, original-image coordinates and candidates from guarded association or local contours. Output includes displacement, relative area and equivalent diameter, overlap, orientation where supported, and a heuristic interval for deciding whether position needs review. Unresolved or competing candidates are withheld. The [geometry guide](phase6-geometry.md) documents thresholds and units.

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

The supplied data contains only rendered CAD views and physical photographs, not full 3D geometry, scale calibration or engineering tolerance specifications. Accurate millimetre-level measurements cannot be established from this data alone. Calibrated 3D metrology requires physical capture, approved CAD tolerances and traceable reference measurements.
