"""Interpretable provisional decisions; no trained probabilities."""
from dataclasses import dataclass
from statistics import median
import math
from backend.inspection.fusion.evidence import InspectionResult


@dataclass(frozen=True)
class Thresholds:
    present_edge: float = .42
    structural_edge: float = .65
    present_range: float = 28.
    flat_range: float = 8.
    flat_edge: float = .18
    peer_range_ratio: float = .50
    peer_highlight_ratio: float = .35
    anomaly_mae: float = 12.
    anomaly_changed_fraction: float = .20

    def __post_init__(self):
        for key, value in vars(self).items():
            if type(value) not in (float,int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid threshold: {key}")
            if key in ('present_edge','structural_edge','flat_edge','peer_range_ratio','peer_highlight_ratio','anomaly_changed_fraction') and value > 1:
                raise ValueError(f"Threshold {key} must be in [0,1]")
        if self.flat_range >= self.present_range or self.flat_edge >= self.present_edge:
            raise ValueError('Flat-region thresholds must be lower than presence thresholds')


def decide(component, evidence, all_evidence, alignment, thresholds=Thresholds()):
    c,e,t=component,evidence,thresholds
    def result(presence, anomaly, status, reason):
        return InspectionResult(c.stencil_id,c.name,c.visibility,presence,anomaly,'NOT_MEASURED','NOT_MEASURED',status,reason,e)
    if c.visibility=='NOT_VISIBLE': return result('NOT_ASSESSABLE','NOT_ASSESSED','NOT_VISIBLE','No CAD pixels in this viewpoint')
    if not alignment.accepted: return result('UNCERTAIN','NOT_ASSESSED','UNCERTAIN',f'Registration quality gate failed: {alignment.reason}')
    if e.quality_issue: return result('UNCERTAIN','NOT_ASSESSED','UNCERTAIN',e.quality_issue)
    # A changed reference is anomaly evidence, never proof of absence.
    changed=e.reference_mae is not None and e.reference_mae>=t.anomaly_mae and e.reference_changed_fraction>=t.anomaly_changed_fraction
    anomaly='DETECTED' if changed else ('NOT_DETECTED' if e.reference_mae is not None else 'NOT_ASSESSED')
    peers=[p for p in all_evidence if p.stencil_id!=e.stencil_id and p.peer_group==e.peer_group and not p.quality_issue and not p.head_conflict and p.edge_support>=t.present_edge and p.interior_range>=t.present_range and p.highlight_contrast>=15 and p.bbox_xywh and e.bbox_xywh and .45<=min(p.bbox_xywh[2:])/min(e.bbox_xywh[2:])<=2.2]
    fastener=e.category in ('bolt','nut','washer')
    if fastener and len(peers)>=2:
        if e.interior_range<=t.flat_range and e.edge_support<=t.flat_edge and abs(e.median_contrast)<=8:
            return result('MISSING','DETECTED' if changed else 'NOT_ASSESSED','MISSING','Flat expected region lacks fastener contour and texture; comparable peer regions have positive visual evidence')
        # A recessed circular hole may preserve edges, but lacks the raised
        # metallic head highlights and interior variation seen in peer bolts.
        if e.category in ('bolt','nut') and e.median_contrast<=-5 and e.interior_range<=t.peer_range_ratio*median(p.interior_range for p in peers) and e.highlight_contrast<=t.peer_highlight_ratio*median(p.highlight_contrast for p in peers):
            return result('MISSING','DETECTED' if changed else 'NOT_ASSESSED','MISSING','Dark, low-texture region lacks raised-head highlights relative to comparable fasteners; consistent with an empty hole')
    if e.category=='structure' and e.edge_support>=t.structural_edge:
        return result('PRESENT',anomaly,'ANOMALOUS' if changed else 'PRESENT','Expected structural boundary has strong observed edge support'+('; reference change detected' if changed else ''))
    if fastener and e.edge_support>=t.present_edge and e.interior_range>=t.present_range and e.highlight_contrast>=15:
        if e.head_conflict:
            return result('UNCERTAIN',anomaly,'ANOMALOUS' if changed else 'UNCERTAIN',e.head_conflict)
        return result('PRESENT',anomaly,'ANOMALOUS' if changed else 'PRESENT','Expected contour, interior texture and highlights support component presence'+('; reference change detected' if changed else ''))
    return result('UNCERTAIN',anomaly,'ANOMALOUS' if changed else 'UNCERTAIN','Reference appearance changed; presence not established' if changed else 'Visual evidence insufficient for presence or absence')
