# Problem statement 2 — dimensional inspection

## 2D prototype

The implemented screen uses the stored CAD-to-photo registration, original-image coordinates and candidates from guarded association or local contours. Output includes displacement, relative area and equivalent diameter, overlap, orientation where supported, and a heuristic interval for deciding whether position needs review. Unresolved or competing candidates are withheld. The [geometry guide](phase6-geometry.md) documents thresholds and units.

## Calibrated 3D production architecture

This is the proposed production design for the second assignment problem. It requires calibrated capture, engineering tolerances and traceable reference measurements.

```mermaid
flowchart LR
    CAD["STEP or native CAD<br/>Datums and tolerances"] --> Align["Datum registration<br/>ICP refinement"]
    Capture["Calibrated multi-view<br/>RGB or depth capture"] --> Reconstruct["Pose and 3D<br/>reconstruction"]
    Reconstruct --> Align
    Align --> Measure["Component correspondence<br/>and measurement"]
    Measure --> Decide["Uncertainty and<br/>tolerance decision"]
    Decide --> Report["Pass, fail or review<br/>with deviation map"]
```

1. Ingest CAD geometry, engineering datum definitions, nominal dimensions and tolerances; maintain units and revisions.
2. Capture calibrated RGB/stereo/depth or structured-light measurements. Establish camera intrinsics, extrinsics, distortion correction and traceable scale.
3. Estimate pose (PnP where 3D-to-2D correspondences exist) and reconstruct a point cloud with coverage checks.
4. Register observed geometry to CAD using appropriate coarse alignment and ICP refinement; preserve datum alignment and avoid fitting away true deviations.
5. Associate parts and measure surface distance, diameter, thickness, position and orientation from suitable geometry.
6. Propagate sensor, calibration and registration uncertainties into the measurements. Compare against supplied engineering tolerances using a documented decision rule and review ambiguous results.
7. Store measurements, calibration provenance, deviation maps and final inspection evidence.

The supplied data contains only rendered CAD views and physical photographs, not full 3D geometry, scale calibration or engineering tolerance specifications. Accurate millimetre-level measurements cannot be established from this data alone. Calibrated 3D metrology requires physical capture, approved CAD tolerances and traceable reference measurements.
