"""Compute geometric metadata from an exact instance-ID raster."""
from dataclasses import dataclass
import math
import cv2
import numpy as np
from backend.inspection.ingestion.dataset_loader import ComponentSpec


@dataclass(frozen=True)
class ComponentGeometry:
    stencil_id: int
    name: str
    node_id: int
    pixel_area: int
    area_ratio: float
    bbox_xywh: tuple[int, int, int, int] | None
    centroid_xy: tuple[float, float] | None
    perimeter_px: float | None
    circularity: float | None
    aspect_ratio: float | None
    orientation_deg: float | None
    connected_regions: int
    visibility: str


def extract_components(ids: np.ndarray, specs: tuple[ComponentSpec, ...], min_pixels: int = 100) -> list[ComponentGeometry]:
    if ids.ndim != 2 or min_pixels < 1:
        raise ValueError('Expected 2D ID mask and positive min_pixels')
    unknown = set(map(int, np.unique(ids))) - {0} - {s.stencil_id for s in specs}
    if unknown:
        raise ValueError(f'Unmapped stencil IDs: {sorted(unknown)}')
    records = []
    for spec in specs:
        y, x = np.nonzero(ids == spec.stencil_id)
        area = len(x)
        common = (spec.stencil_id, spec.name, spec.node_id, area, area / ids.size)
        if not area:
            records.append(ComponentGeometry(*common, None, None, None, None, None, None, 0, 'NOT_VISIBLE'))
            continue
        x0, y0 = int(x.min()), int(y.min())
        w, h = int(x.max()) - x0 + 1, int(y.max()) - y0 + 1
        local = (ids[y0:y0+h, x0:x0+w] == spec.stencil_id).astype(np.uint8)
        contours, _ = cv2.findContours(local, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        perimeter = sum(cv2.arcLength(c, True) for c in contours)
        contour_area = sum(cv2.contourArea(c, oriented=True) for c in contours)
        circularity = 4 * math.pi * abs(contour_area) / perimeter**2 if perimeter else None
        regions = cv2.connectedComponents(local, connectivity=8)[0] - 1
        orientation = None
        if area >= 3:
            cov = np.cov(np.stack([x, y]))
            vals, vecs = np.linalg.eigh(cov)
            if vals[-1] > 1e-8 and vals[0] / vals[-1] < .95:
                v = vecs[:, -1]
                orientation = float(math.degrees(math.atan2(v[1], v[0])) % 180)
        records.append(ComponentGeometry(*common, (x0,y0,w,h), (float(x.mean()),float(y.mean())), float(perimeter), circularity, w/h, orientation, regions, 'LOW_RESOLUTION' if area < min_pixels else 'VISIBLE'))
    return records
