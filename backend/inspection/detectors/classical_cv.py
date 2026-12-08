"""Local structural evidence from coherent CAD-projected regions."""
from dataclasses import dataclass

import cv2
import numpy as np
from backend.inspection.fusion.evidence import Evidence,category,peer_group


FASTENERS = frozenset(('bolt', 'nut', 'washer'))


@dataclass(frozen=True)
class ProjectedRegion:
    bbox: tuple[int, int, int, int]
    island_bbox: tuple[int, int, int, int]
    area: int
    island_area: int
    count: int


def _locate(ids, component):
    if component.bbox_xywh is None:
        return None
    yy, xx = np.nonzero(ids == component.stencil_id)
    if not xx.size:
        return None
    left, top, right, bottom = int(xx.min()), int(yy.min()), int(xx.max())+1, int(yy.max())+1
    local = (ids[top:bottom, left:right] == component.stencil_id).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(local)
    index = int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))+1
    x, y, w, h, area = map(int, stats[index])
    region = ProjectedRegion((left, top, right-left, bottom-top), (left+x, top+y, w, h), len(xx), area, n-1)
    return region, labels[y:y+h, x:x+w] == index


def inspect_components(ids, real, valid, components, reference=None, ref_valid=None, *, area_scale=1.):
    families = {}
    locations = []
    islands = np.zeros_like(ids)
    for component in components:
        located = _locate(ids, component)
        locations.append(located[0] if located else None)
        if located is None:
            continue
        region, island = located
        x, y, w, h = region.island_bbox
        window = islands[y:y+h, x:x+w]
        window[island] = component.stencil_id
        if (component.visibility != 'VISIBLE' or category(component.name) not in FASTENERS
                or region.island_area < .60*region.area or min(w, h) < 12):
            continue
        group = peer_group(component.name)
        families.setdefault(group, []).append(component.stencil_id)

    results = []
    for component, region in zip(components, locations):
        island = None
        if region is not None:
            x, y, w, h = region.island_bbox
            island = islands[y:y+h, x:x+w] == component.stencil_id
        peer_ids = families.get(peer_group(component.name), [])
        peers = None
        if len(peer_ids) > 1:
            peers = np.zeros(256, dtype=bool)
            peers[peer_ids] = True
            peers[component.stencil_id] = False
        results.append(_measure(ids, real, valid, component, region, island, reference, ref_valid,
                                area_scale, islands, peers))
    return results


def inspect_component(ids, real, valid, component, reference=None, ref_valid=None):
    region, island = _locate(ids, component) or (None, None)
    return _measure(ids, real, valid, component, region, island, reference, ref_valid, 1., None, None)


def _measure(ids, real, valid, component, region, island, reference, ref_valid, area_scale, islands, peer_ids):
    c=component; cat=category(c.name); group=peer_group(c.name)
    if c.bbox_xywh is None:
        return Evidence(c.stencil_id,cat,group,0,None,quality_issue='No visible CAD pixels')
    if region is None: return Evidence(c.stencil_id,cat,group,0,None,quality_issue='Projected region outside image')
    expected_area = c.pixel_area * area_scale
    frac = region.island_area / expected_area
    projected_area = region.area / expected_area
    projected = dict(projected_bbox_xywh=region.bbox, projected_area_fraction=projected_area,
                     connected_regions=region.count)
    bbox = region.island_bbox
    bx,by,w,h = bbox
    quality=None
    if c.visibility!='VISIBLE': quality='Low-resolution CAD region'
    elif projected_area < .90: quality='Projected region loses too much of its expected area'
    elif region.island_area / region.area < .60: quality='Fragmented CAD region lacks a dominant island'
    elif min(w,h)<12: quality='Coherent region too narrow for reliable inspection'
    if quality: return Evidence(c.stencil_id,cat,group,frac,bbox,quality_issue=quality,**projected)
    pad=max(8,int(min(w,h)*.25)); l=max(0,bx-pad); t=max(0,by-pad); r=min(ids.shape[1],bx+w+pad); b=min(ids.shape[0],by+h+pad)
    mask=np.zeros((b-t,r-l),np.uint8)
    mask[by-t:by-t+h,bx-l:bx-l+w]=island
    crop=real[t:b,l:r]; v=valid[t:b,l:r]; m=mask.astype(bool)
    opaque=float(v[m].mean())
    if opaque<.90: return Evidence(c.stencil_id,cat,group,frac,bbox,opaque,quality_issue='Insufficient opaque pixels',**projected)
    gray=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
    k=max(3,int(min(w,h)*.09)|1)
    # Cap kernel on large structural components for efficient erosion.
    k=min(k,31)
    interior=cv2.erode(mask,np.ones((k,k),np.uint8)).astype(bool)&v
    if not interior.any(): interior=m&v
    local_ids = ids[t:b,l:r]
    same_id = local_ids == c.stencil_id
    neighbors = np.zeros_like(m)
    if peer_ids is not None:
        # Concentric bolts and washers deliberately share boundaries across families.
        adjacent = peer_ids[islands[t:b,l:r]]
        neighbors = cv2.dilate(adjacent.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    ring=cv2.dilate(mask,np.ones((max(3,pad)|1,)*2,np.uint8)).astype(bool)&~same_id&v&~neighbors
    if not ring.any(): return Evidence(c.stencil_id,cat,group,frac,bbox,opaque,quality_issue='No valid surrounding context',**projected)
    edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),0),20,50)
    clean=cv2.erode(v.astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
    clean &= ~neighbors & ~(same_id & ~m)
    edges[~clean]=0
    dist=cv2.distanceTransform(255-edges,cv2.DIST_L2,3)
    full_boundary=mask.astype(bool)&~cv2.erode(mask,np.ones((3,3),np.uint8)).astype(bool)
    boundary=full_boundary&clean
    boundary_fraction = float(boundary.sum() / max(1, full_boundary.sum()))
    if boundary_fraction < .70:
        return Evidence(c.stencil_id,cat,group,frac,bbox,opaque,quality_issue='Too little isolated, valid contour',
                        contour_valid_fraction=boundary_fraction,**projected)
    hits = dist[boundary] <= max(3,min(18,min(w,h)*.07))
    support=float(hits.mean())
    arr=gray[interior]; p10,p90=np.percentile(arr,[10,90]); ambient=float(np.median(gray[ring]))
    edge_sectors = core_median = core_highlight = None
    if cat in FASTENERS:
        y_edges, x_edges = np.nonzero(boundary)
        sectors = (x_edges >= bx-l+w/2).astype(int) + 2*(y_edges >= by-t+h/2)
        totals = np.bincount(sectors, minlength=4)
        supported = np.bincount(sectors[hits], minlength=4)
        edge_sectors = int(np.count_nonzero((totals >= 4) & (supported >= .25*totals)))
        if cat in ('bolt', 'nut'):
            depth = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
            core = gray[interior & (depth >= .55*depth.max())]
            if core.size >= 12:
                core_median, core_highlight = (float(q-ambient) for q in np.percentile(core, [50, 90]))
    mae=changed=None
    if reference is not None and ref_valid is not None:
        use=m&v&ref_valid[t:b,l:r]
        if use.sum()>=.90*m.sum():
            diff=np.abs(crop.astype(np.int16)-reference[t:b,l:r].astype(np.int16)).mean(axis=2)[use]
            mae=float(diff.mean()); changed=float((diff>=15).mean())
    return Evidence(c.stencil_id,cat,group,frac,bbox,opaque,support,float(p90-p10),float(arr.std()),
                    float(np.median(arr)-ambient),float(p90-ambient),mae,changed,
                    contour_valid_fraction=boundary_fraction,edge_sectors=edge_sectors,
                    core_median_contrast=core_median,core_highlight_contrast=core_highlight,**projected)
