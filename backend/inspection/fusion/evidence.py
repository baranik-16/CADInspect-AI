"""Typed, serializable Phase 1 inspection contracts."""
from dataclasses import dataclass
import re


def category(name: str) -> str:
    name=name.casefold()
    if 'washer' in name: return 'washer'
    if 'bolt' in name: return 'bolt'
    if 'nut' in name: return 'nut'
    if any(k in name for k in ('box','plate','cover')): return 'structure'
    return 'other'


def peer_group(name: str) -> str:
    # Repeated family names only; no assembly-specific identifiers.
    return re.sub(r'[\s_.-]*\d+$','',name.casefold()).strip()


@dataclass(frozen=True)
class Evidence:
    stencil_id: int
    category: str
    peer_group: str
    dominant_fraction: float
    bbox_xywh: tuple[int,int,int,int] | None
    valid_fraction: float | None = None
    edge_support: float | None = None
    interior_range: float | None = None
    interior_std: float | None = None
    median_contrast: float | None = None
    highlight_contrast: float | None = None
    reference_mae: float | None = None
    reference_changed_fraction: float | None = None
    quality_issue: str | None = None
    projected_bbox_xywh: tuple[int, int, int, int] | None = None
    projected_area_fraction: float | None = None
    connected_regions: int | None = None
    contour_valid_fraction: float | None = None
    edge_sectors: int | None = None
    core_median_contrast: float | None = None
    core_highlight_contrast: float | None = None

    @property
    def head_conflict(self) -> str | None:
        if self.edge_sectors is not None and self.edge_sectors < 2:
            return 'Observed contour support is concentrated on one side'
        if (self.category in ('bolt', 'nut') and self.core_median_contrast is not None
                and self.core_highlight_contrast is not None
                and self.core_median_contrast <= -10 and self.core_highlight_contrast <= 5):
            return 'Dark component core conflicts with apparent raised-head highlights'
        return None


@dataclass(frozen=True)
class InspectionResult:
    stencil_id: int
    name: str
    visibility: str
    presence: str
    anomaly: str
    position: str
    dimension: str
    status: str
    reason: str
    evidence: Evidence
