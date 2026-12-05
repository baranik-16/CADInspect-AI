"""Local structural evidence from coherent CAD-projected regions."""
import cv2
import numpy as np
from backend.inspection.fusion.evidence import Evidence,category,peer_group


def inspect_component(ids, real, valid, component, reference=None, ref_valid=None):
    c=component; cat=category(c.name); group=peer_group(c.name)
    if c.bbox_xywh is None:
        return Evidence(c.stencil_id,cat,group,0,None,quality_issue='No visible CAD pixels')
    # Use the actual projected ID grid, which may have shifted relative to CAD.
    yy,xx=np.nonzero(ids==c.stencil_id)
    if not len(xx): return Evidence(c.stencil_id,cat,group,0,None,quality_issue='Projected region outside image')
    x0,y0=int(xx.min()),int(yy.min()); x1,y1=int(xx.max())+1,int(yy.max())+1
    local=(ids[y0:y1,x0:x1]==c.stencil_id).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(local)
    index=int(np.argmax(stats[1:,4]))+1
    x,y,w,h,area=map(int,stats[index]); frac=area/c.pixel_area
    bx,by=x0+x,y0+y; bbox=(bx,by,w,h)
    quality=None
    if c.visibility!='VISIBLE': quality='Low-resolution CAD region'
    elif frac<.60: quality='Fragmented or clipped CAD region'
    elif min(w,h)<12: quality='Coherent region too narrow for reliable inspection'
    if quality: return Evidence(c.stencil_id,cat,group,frac,bbox,quality_issue=quality)
    pad=max(8,int(min(w,h)*.25)); l=max(0,bx-pad); t=max(0,by-pad); r=min(ids.shape[1],bx+w+pad); b=min(ids.shape[0],by+h+pad)
    mask=np.zeros((b-t,r-l),np.uint8)
    mask[by-t:by-t+h,bx-l:bx-l+w]=(labels[y:y+h,x:x+w]==index)
    crop=real[t:b,l:r]; v=valid[t:b,l:r]; m=mask.astype(bool)
    opaque=float(v[m].mean())
    if opaque<.90: return Evidence(c.stencil_id,cat,group,frac,bbox,opaque,quality_issue='Insufficient opaque pixels')
    gray=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
    k=max(3,int(min(w,h)*.09)|1)
    # Cap kernel on large structural components for efficient erosion.
    k=min(k,31)
    interior=cv2.erode(mask,np.ones((k,k),np.uint8)).astype(bool)&v
    if not interior.any(): interior=m&v
    ring=cv2.dilate(mask,np.ones((max(3,pad)|1,)*2,np.uint8)).astype(bool)&~m&v
    if not ring.any(): return Evidence(c.stencil_id,cat,group,frac,bbox,opaque,quality_issue='No valid surrounding context')
    edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),0),20,50)
    clean=cv2.erode(v.astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
    edges[~clean]=0
    dist=cv2.distanceTransform(255-edges,cv2.DIST_L2,3)
    boundary=(mask-cv2.erode(mask,np.ones((3,3),np.uint8))).astype(bool)&clean
    if not boundary.any(): return Evidence(c.stencil_id,cat,group,frac,bbox,opaque,quality_issue='No valid contour pixels')
    support=float((dist[boundary]<=max(3,min(18,min(w,h)*.07))).mean())
    arr=gray[interior]; p10,p90=np.percentile(arr,[10,90]); ambient=float(np.median(gray[ring]))
    mae=changed=None
    if reference is not None and ref_valid is not None:
        use=m&v&ref_valid[t:b,l:r]
        if use.sum()>=.90*m.sum():
            diff=np.abs(crop.astype(np.int16)-reference[t:b,l:r].astype(np.int16)).mean(axis=2)[use]
            mae=float(diff.mean()); changed=float((diff>=15).mean())
    return Evidence(c.stencil_id,cat,group,frac,bbox,opaque,support,float(p90-p10),float(arr.std()),float(np.median(arr)-ambient),float(p90-ambient),mae,changed)
