"""Bounded translation registration for near-aligned CAD projections."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class Alignment:
    dx: float
    dy: float
    coverage: float
    median_residual_px: float
    accepted: bool
    method: str
    reason: str


def register(ids: np.ndarray, real: np.ndarray, valid: np.ndarray) -> Alignment:
    """Use the exterior assembly silhouette, not individual fasteners, as anchor.

    Coverage is an edge proximity statistic, not a registration probability.
    Translation only; scale/perspective changes are not estimated here.
    """
    h, w = ids.shape
    if real.shape[:2] != (h, w) or valid.shape != (h, w):
        raise ValueError('Phase 1 requires matching CAD/mask/photo dimensions')
    s = min(1., 1000 / max(h, w))
    size = (round(w*s), round(h*s))
    silhouette = cv2.resize((ids != 0).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    silhouette = cv2.morphologyEx(silhouette, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
    contours, _ = cv2.findContours(silhouette, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return Alignment(0,0,0,0,False,'none','Empty CAD foreground')
    c = max(contours, key=cv2.contourArea)[:,0]
    x,y = c.T
    if len(x) < 40 or np.ptp(x) < 12 or np.ptp(y) < 12:
        return Alignment(0,0,0,0,False,'none','Insufficient exterior anchors')
    gray = cv2.cvtColor(cv2.resize(real,size,interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY)
    v = cv2.resize(valid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    edges = cv2.Canny(cv2.GaussianBlur(gray,(5,5),0),20,50)
    edges[~cv2.erode(v.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)] = 0
    if not edges.any():
        return Alignment(0,0,0,0,False,'none','No valid physical-image edges')
    distance = cv2.distanceTransform(255-edges,cv2.DIST_L2,5)
    tolerance = 4.0 if s < 1 else max(2.,max(h,w)*.004)
    def evaluate(dx,dy):
        xx,yy=x+dx,y+dy
        inside=(xx>=0)&(xx<size[0])&(yy>=0)&(yy<size[1])
        z=np.full(len(x), 3*tolerance, dtype=np.float32)
        z[inside]=distance[yy[inside],xx[inside]]
        z[inside & ~v[np.clip(yy,0,size[1]-1),np.clip(xx,0,size[0]-1)]]=3*tolerance
        # Require support on all four spatial sectors, not just one long edge.
        sectors=[(x<=np.median(x))&(y<=np.median(y)),(x>np.median(x))&(y<=np.median(y)),(x<=np.median(x))&(y>np.median(y)),(x>np.median(x))&(y>np.median(y))]
        sector_support=min(float((z[q]<=tolerance).mean()) for q in sectors if q.any())
        return float(np.minimum(z,3*tolerance).mean()),float((z<=tolerance).mean()),float(np.median(z)),sector_support
    initial=evaluate(0,0)
    def acceptable(q): return q[1]>=.75 and q[2]<=tolerance*.75 and q[3]>=.45
    # Prefer identity when already well aligned; avoid fitting away defects.
    if acceptable(initial):
        return Alignment(0,0,initial[1],initial[2]/s,True,'identity','Exterior anchors support supplied coordinate grid')
    radius=max(2,round(max(size)*.015))
    candidates=[(evaluate(dx,dy),dx,dy) for dx in range(-radius,radius+1,2) for dy in range(-radius,radius+1,2)]
    q,dx,dy=min(candidates,key=lambda a:a[0][0])
    q,dx,dy=min([(evaluate(i,j),i,j) for i in range(max(-radius,dx-1),min(radius,dx+1)+1) for j in range(max(-radius,dy-1),min(radius,dy+1)+1)],key=lambda a:a[0][0])
    ok=acceptable(q) and q[0]<.8*initial[0] and abs(dx)<radius and abs(dy)<radius
    return Alignment(dx/s,dy/s,q[1],q[2]/s,ok,'translation','Improved exterior alignment' if ok else 'Insufficient or ambiguous exterior alignment; review required')


def project_ids(ids: np.ndarray, alignment: Alignment) -> np.ndarray:
    transform=np.float32([[1,0,alignment.dx],[0,1,alignment.dy]])
    return cv2.warpAffine(ids,transform,(ids.shape[1],ids.shape[0]),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)


def align_reference(reference, ref_valid, real, valid):
    """Photo-to-photo translation via phase correlation, followed by residual check."""
    h,w=real.shape[:2]
    s=min(1.,1000/max(h,w)); size=(round(w*s),round(h*s))
    def gray(im): return cv2.cvtColor(cv2.resize(im,size,interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY).astype(np.float32)
    a,b=gray(reference),gray(real)
    window=cv2.createHanningWindow(size,cv2.CV_32F)
    (dx,dy),response=cv2.phaseCorrelate(a,b,window)
    if not np.isfinite([dx,dy,response]).all() or response<.25 or max(abs(dx),abs(dy))>max(size)*.015:
        return None,None,{'accepted':False,'reason':'Reference registration failed','response':float(response) if np.isfinite(response) else None}
    if max(abs(dx),abs(dy))<.5: dx=dy=0.
    mat=np.float32([[1,0,dx/s],[0,1,dy/s]])
    ref=cv2.warpAffine(reference,mat,(w,h),flags=cv2.INTER_LINEAR)
    rv=cv2.warpAffine(ref_valid.astype(np.uint8),mat,(w,h),flags=cv2.INTER_NEAREST).astype(bool)
    usable=rv&valid
    if not usable.any(): return None,None,{'accepted':False,'reason':'No valid overlap'}
    # Sample full image; robust to a small number of altered parts.
    diff=np.abs(cv2.cvtColor(ref,cv2.COLOR_RGB2GRAY).astype(np.int16)-cv2.cvtColor(real,cv2.COLOR_RGB2GRAY).astype(np.int16))
    median=float(np.median(diff[usable])); ok=median<=12 and float(usable.mean())>=.85
    return (ref if ok else None),(rv if ok else None),{'accepted':ok,'response':float(response),'dx':dx/s,'dy':dy/s,'median_gray_residual':median}
