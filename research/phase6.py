"""Pixel-space geometry diagnostics; candidate identity is never inferred from overlap."""
from pathlib import Path
import argparse, json, math
from collections import Counter
import cv2
import numpy as np
from PIL import Image
from backend.inspection.analyze import write_csv
from backend.inspection.ingestion.dataset_loader import dataset_root, discover
from backend.inspection.ingestion.mask_decoder import decode_mask, load_image
from backend.inspection.registration.alignment import Alignment, project_ids, project_cad
from backend.inspection.detectors.vision import make_region
from backend.inspection.fusion.evidence import Evidence


def shape(mask):
    y,x=np.nonzero(mask)
    if len(x)<3: raise ValueError('Empty or insufficient mask')
    cov=np.cov(np.stack([x,y])); eig,vec=np.linalg.eigh(cov)
    angle=None if eig[1]<=0 or eig[0]/eig[1]>.75 else float(np.degrees(np.arctan2(vec[1,1],vec[0,1]))%180)
    return dict(centroid=[float(x.mean()),float(y.mean())], area=int(len(x)), width=int(np.ptp(x)+1),height=int(np.ptp(y)+1),angle_deg=angle)


def measure(expected, observed):
    a,b=shape(expected),shape(observed); dx,dy=np.subtract(b['centroid'],a['centroid']); ratio=b['area']/a['area']
    angle=None if a['angle_deg'] is None or b['angle_deg'] is None else float((b['angle_deg']-a['angle_deg']+90)%180-90)
    return dict(dx_px=float(dx),dy_px=float(dy),displacement_px=float(np.hypot(dx,dy)),relative_displacement=float(np.hypot(dx,dy)/math.sqrt(a['area'])),area_ratio=ratio,equivalent_diameter_ratio=math.sqrt(ratio),width_ratio=b['width']/a['width'],height_ratio=b['height']/a['height'],orientation_delta_deg=angle,iou=float(np.count_nonzero(expected&observed)/np.count_nonzero(expected|observed)))


def contour_candidate(rgb, expected, valid, *, competing=None):
    """Local closed-edge proposals, not semantic detections. No synthetic truth input."""
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY); area=int(expected.sum()); best=None
    if area<100 or not valid[expected].all(): return None
    smoothed = cv2.GaussianBlur(gray,(3,3),0)
    for low,high in [(20,50),(40,100),(70,150)]:
        edge=cv2.Canny(smoothed,low,high); edge[~valid]=0
        contours,_=cv2.findContours(edge,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            ar=cv2.contourArea(c)
            if not .35*area<=ar<=2.5*area: continue
            x,y,w,h=cv2.boundingRect(c)
            if x==0 or y==0 or x+w>=gray.shape[1] or y+h>=gray.shape[0]: continue
            m=np.zeros(gray.shape,np.uint8); cv2.drawContours(m,[c],-1,1,-1); m=m.astype(bool)
            if not usable_candidate(m,expected,valid,competing): continue
            q=measure(expected,m); score=q['iou']-.15*abs(math.log(q['area_ratio']))
            if q['iou']>=.2 and (best is None or score>best[0]): best=(score,m)
    return None if best is None else best[1]


def usable_candidate(mask, expected, valid, competing=None):
    if mask.shape != expected.shape or mask.sum()<3 or not valid[mask].all():
        return False
    if mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any():
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if stats[1:,cv2.CC_STAT_AREA].max()<.85*mask.sum():
        return False
    support = np.count_nonzero(mask & expected)
    if support<.20*mask.sum():
        return False
    if competing is None:
        return True
    overlaps = np.bincount(competing[mask].astype(int), minlength=256)[1:]
    return overlaps.max(initial=0)<.5*support


def reference_candidate(rgb, reference, expected):
    """Masked local template search; returns a transformed reference mask hypothesis.

    Uses a normal photograph, not CAD appearance or synthetic transformed truth.
    A high score is not proof of identity or physical size.
    """
    # Bound search cost and restore candidate to original pixel grid.
    h0,w0=expected.shape; factor=min(1.,240/max(h0,w0))
    if factor<1:
        size=(max(1,round(w0*factor)),max(1,round(h0*factor)))
        small=cv2.resize(expected.astype(np.uint8),size,interpolation=cv2.INTER_NEAREST).astype(bool)
        if not small.any(): return None,None
        candidate,score=reference_candidate(cv2.resize(rgb,size,interpolation=cv2.INTER_AREA),cv2.resize(reference,size,interpolation=cv2.INTER_AREA),small)
        return (None if candidate is None else cv2.resize(candidate.astype(np.uint8),(w0,h0),interpolation=cv2.INTER_NEAREST).astype(bool)),score
    y,x=np.nonzero(expected); l,t,r,b=x.min(),y.min(),x.max()+1,y.max()+1
    if min(r-l,b-t)<12: return None,None
    pad=max(r-l,b-t); x0=max(0,l-pad); y0=max(0,t-pad); x1=min(rgb.shape[1],r+pad); y1=min(rgb.shape[0],b+pad)
    gray=cv2.cvtColor(rgb[y0:y1,x0:x1],cv2.COLOR_RGB2GRAY).astype(np.float32)
    ref=cv2.cvtColor(reference[t:b,l:r],cv2.COLOR_RGB2GRAY).astype(np.float32)
    mask=expected[t:b,l:r].astype(np.uint8); h,w=mask.shape; n=int(np.ceil(np.hypot(h,w)))+4
    canvas=np.zeros((n,n),np.float32); m=np.zeros((n,n),np.uint8); ox=(n-w)//2; oy=(n-h)//2; canvas[oy:oy+h,ox:ox+w]=ref; m[oy:oy+h,ox:ox+w]=mask
    best=None
    for scale in (.65,.75,.85,1.,1.15):
        for angle in (-45,-30,-15,0,15,30,45):
            mat=cv2.getRotationMatrix2D(((n-1)/2,(n-1)/2),angle,scale)
            mm=cv2.warpAffine(m,mat,(n,n),flags=cv2.INTER_NEAREST); xx,yy,ww,hh=cv2.boundingRect(mm)
            if ww<4 or hh<4 or ww>gray.shape[1] or hh>gray.shape[0]: continue
            mm=mm[yy:yy+hh,xx:xx+ww]; tpl=cv2.warpAffine(canvas,mat,(n,n))[yy:yy+hh,xx:xx+ww]
            # Masked zero-mean correlation, computed via unnormalised correlations.
            count=float(mm.sum()); mu=float((tpl*mm).sum()/count); z=(tpl-mu)*mm; norm=float(np.linalg.norm(z))
            if norm<1e-5: continue
            dot=cv2.matchTemplate(gray,z,cv2.TM_CCORR); sums=cv2.matchTemplate(gray,mm.astype(np.float32),cv2.TM_CCORR); sq=cv2.matchTemplate(gray*gray,mm.astype(np.float32),cv2.TM_CCORR)
            var=np.maximum(sq-sums*sums/count,0); corr=np.divide(dot,norm*np.sqrt(var),out=np.full_like(dot,-1),where=var>count*4); corr=np.clip(corr,-1,1)
            _,score,_,loc=cv2.minMaxLoc(corr)
            if best is None or score>best[0]: best=(float(score),loc,mm.copy())
    if best is None or best[0]<.65: return None,None if best is None else best[0]
    score,(xx,yy),mm=best; result=np.zeros(expected.shape,bool); hh,ww=mm.shape; result[y0+yy:y0+yy+hh,x0+xx:x0+xx+ww]=mm.astype(bool)
    return result,score


def diagnostic(expected, candidate, residual=0., position_limit=.10, size_limit=.15):
    q=measure(expected,candidate); delta=q['displacement_px']; threshold=position_limit*math.sqrt(expected.sum())
    allowance=2*max(0.,residual)
    lower,upper=max(0.,delta-allowance),delta+allowance
    position = ('REVIEW_DEVIATION' if lower>threshold else 'REVIEW_UNCERTAIN'
                if upper>threshold else 'WITHIN_SCREENING_LIMIT')
    return {**q,'position_flag':position,'size_flag':'REVIEW_DEVIATION' if abs(q['equivalent_diameter_ratio']-1)>size_limit else 'WITHIN_SCREENING_LIMIT',
            'position_screen_px':float(threshold),'diameter_ratio_screen':size_limit,
            'registration_allowance_px':allowance,'displacement_screen_range_px':[lower,upper]}


def overlay(rgb, expected, observed, path):
    out=rgb.copy()
    for mask,color in [(expected,(60,150,255)),(observed,(255,170,35))]:
        if mask is None: continue
        cs,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(out,cs,-1,color,2)
    if observed is not None:
        a=tuple(np.rint(shape(expected)['centroid']).astype(int)); b=tuple(np.rint(shape(observed)['centroid']).astype(int)); cv2.arrowedLine(out,a,b,(255,255,255),2,tipLength=.15)
    Image.fromarray(out).save(path)


FIELDS=['dx_px','dy_px','displacement_px','relative_displacement','area_ratio','equivalent_diameter_ratio','width_ratio','height_ratio','orientation_delta_deg','iou','position_flag','size_flag','position_screen_px','diameter_ratio_screen','registration_allowance_px','displacement_screen_range_px']

def base_row(**kw): return {**kw,'candidate_source':None,'geometry_state':'NOT_MEASURED','reason':None,'identity_verified':False,**dict.fromkeys(FIELDS)}

def dump(path,data): path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')


def inspect(dataset, reports, out, *, progress=None):
    out.mkdir(parents=True,exist_ok=True); summary=[]
    with dataset_root(dataset) as root:
        for ai,a in enumerate(discover(root),1):
            ids=decode_mask(a.mask); cad,_=load_image(a.cad)
            for p in a.real_images:
                rel=Path(f'assembly_{ai:02d}')/p.stem; src=reports/rel; dest=out/rel; dest.mkdir(parents=True,exist_ok=True)
                report=json.loads((src/'inspection.json').read_text(encoding='utf-8'))
                if report['assembly_id']!=a.assembly_id or report['image']!=p.name: raise ValueError('Report/dataset mismatch')
                alignment=Alignment(**report['alignment']); real,valid=load_image(p); projected=project_ids(ids,alignment); rows=[]
                aligned_cad = project_cad(cad, alignment)
                evidence = {r['stencil_id']: Evidence(**r['evidence']) for r in report['components']}
                families = {}
                for e in evidence.values():
                    if not e.quality_issue and e.bbox_xywh:
                        families.setdefault(e.peer_group, []).append(e.stencil_id)
                for r in report['components']:
                    i=r['stencil_id']; row=base_row(stencil_id=i,name=r['name'],presence=r['presence']); rows.append(row); e=evidence[i]
                    if not alignment.accepted or e.quality_issue or not e.bbox_xywh or r['presence']!='PRESENT':
                        row['reason']='Registration, quality or presence gate'; continue
                    reg=make_region(aligned_cad,real,projected,valid,e); candidate=None
                    x,y=reg.origin; h,w=reg.expected.shape
                    grid=projected[y:y+h,x:x+w]
                    peer_ids=[j for j in families.get(e.peer_group,[]) if j!=i]
                    competing=np.where(np.isin(grid,peer_ids),grid,0) if peer_ids else None
                    v=r.get('vision') or {}; sam=v.get('sam') or {}; maskfile=src/'vision'/str(i)/'candidate_mask.png'
                    fusion = r.get('fusion')
                    match = (fusion or {}).get('assignment') or {}
                    usable_sam = alignment.revision is None or fusion is None or (
                        match.get('state') == 'MATCHED' and match.get('source_stencil') == i)
                    if usable_sam and sam and maskfile.is_file() and sam.get('valid_fraction',0)>=.95:
                        with Image.open(maskfile) as mask_image:
                            m=np.asarray(mask_image.convert('L'))>0
                        if usable_candidate(m,reg.expected,reg.valid,competing): candidate=m; row['candidate_source']='SAM'
                    if candidate is None:
                        candidate=contour_candidate(reg.real,reg.expected,reg.valid,competing=competing); row['candidate_source']='closed_edge' if candidate is not None else None
                    if candidate is None: row['reason']='No suitable local candidate'; continue
                    row.update(diagnostic(reg.expected,candidate,alignment.median_residual_px),geometry_state='PROVISIONAL',reason='Candidate identity and physical calibration unverified')
                    overlay(reg.real,reg.expected,candidate,dest/f'{i}_geometry.png')
                write_csv(dest/'geometry.csv',rows); dump(dest/'geometry.json',rows)
                rec={'assembly_id':a.assembly_id,'image':p.name,'counts':dict(Counter(r['geometry_state'] for r in rows))}; summary.append(rec); print(rec,flush=True)
                if progress is not None:
                    progress(len(summary))
    dump(out/'summary.json',summary)


def evaluate(synthetic,out):
    out.mkdir(parents=True,exist_ok=True); records=json.loads((synthetic/'manifest.json').read_text(encoding='utf-8'))['records']; rows=[]
    for r in records:
        folder=synthetic/'samples'/r['sample_id']; expected=np.asarray(Image.open(folder/'expected_mask.png').convert('L'))>0; truth=np.asarray(Image.open(folder/'synthetic_mask.png').convert('L'))>0; rgb=np.asarray(Image.open(folder/'real.png').convert('RGB')); candidate=contour_candidate(rgb,expected,np.ones(expected.shape,bool))
        row=base_row(sample_id=r['sample_id'],defect=r['defect']); row.update(truth_displacement_px=None,truth_diameter_ratio=None,centroid_error_px=None,diameter_ratio_error=None); rows.append(row)
        # Truth is used only after candidate generation. Missing and occlusion are not metrology targets.
        if truth.any() and r['defect']!='occluded':
            t=measure(expected,truth); row.update(truth_displacement_px=t['displacement_px'],truth_diameter_ratio=t['equivalent_diameter_ratio'])
        if candidate is None: row['reason']='No suitable local candidate'; continue
        q=diagnostic(expected,candidate); row.update(q,geometry_state='PROVISIONAL',candidate_source='closed_edge',reason='Synthetic candidate, identity unverified')
        if row['truth_displacement_px'] is not None:
            row['centroid_error_px']=float(np.linalg.norm(np.subtract(shape(truth)['centroid'],shape(candidate)['centroid']))); row['diameter_ratio_error']=abs(q['equivalent_diameter_ratio']-row['truth_diameter_ratio'])
    write_csv(out/'synthetic_geometry.csv',rows); summary=[]
    for kind in sorted({r['defect'] for r in rows}):
        group=[r for r in rows if r['defect']==kind]; errors=[r['centroid_error_px'] for r in group if r['centroid_error_px'] is not None]; sizes=[r['diameter_ratio_error'] for r in group if r['diameter_ratio_error'] is not None]
        summary.append(dict(defect=kind,total=len(group),candidate_count=sum(r['geometry_state']=='PROVISIONAL' for r in group),mean_centroid_error_px=float(np.mean(errors)) if errors else None,mean_diameter_ratio_error=float(np.mean(sizes)) if sizes else None))
    write_csv(out/'synthetic_summary.csv',summary); dump(out/'synthetic_summary.json',summary); print(json.dumps(summary,indent=2))


def evaluate_reference(synthetic,out):
    out.mkdir(parents=True,exist_ok=True); records=json.loads((synthetic/'manifest.json').read_text(encoding='utf-8'))['records']; rows=[]
    normal={r['source_id']:r['sample_id'] for r in records if r['defect']=='normal'}
    for r in records:
        folder=synthetic/'samples'/r['sample_id']; expected=np.asarray(Image.open(folder/'expected_mask.png').convert('L'))>0; truth=np.asarray(Image.open(folder/'synthetic_mask.png').convert('L'))>0; rgb=np.asarray(Image.open(folder/'real.png').convert('RGB')); ref=np.asarray(Image.open(synthetic/'samples'/normal[r['source_id']]/'real.png').convert('RGB'))
        candidate,score=reference_candidate(rgb,ref,expected); row=base_row(sample_id=r['sample_id'],defect=r['defect']); row.update(template_score=score,truth_displacement_px=None,truth_diameter_ratio=None,centroid_error_px=None,diameter_ratio_error=None); rows.append(row)
        if truth.any() and r['defect']!='occluded':
            t=measure(expected,truth); row.update(truth_displacement_px=t['displacement_px'],truth_diameter_ratio=t['equivalent_diameter_ratio'])
        if candidate is None: row['reason']='No suitable template match'; continue
        q=diagnostic(expected,candidate); row.update(q,geometry_state='PROVISIONAL',candidate_source='reference_template',reason='Transformed reference mask hypothesis, not independent segmentation')
        if row['truth_displacement_px'] is not None:
            row['centroid_error_px']=float(np.linalg.norm(np.subtract(shape(truth)['centroid'],shape(candidate)['centroid']))); row['diameter_ratio_error']=abs(q['equivalent_diameter_ratio']-row['truth_diameter_ratio'])
    write_csv(out/'reference_geometry.csv',rows); summary=[]
    for kind in sorted({r['defect'] for r in rows}):
        group=[r for r in rows if r['defect']==kind]; errors=[r['centroid_error_px'] for r in group if r['centroid_error_px'] is not None]; sizes=[r['diameter_ratio_error'] for r in group if r['diameter_ratio_error'] is not None]
        summary.append(dict(defect=kind,total=len(group),candidate_count=sum(r['geometry_state']=='PROVISIONAL' for r in group),mean_centroid_error_px=float(np.mean(errors)) if errors else None,mean_diameter_ratio_error=float(np.mean(sizes)) if sizes else None))
    write_csv(out/'reference_summary.csv',summary); dump(out/'reference_summary.json',summary); print(json.dumps(summary,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('inspect'); a.add_argument('dataset',type=Path); a.add_argument('--reports',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('evaluate'); a.add_argument('synthetic',type=Path); a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('evaluate-reference'); a.add_argument('synthetic',type=Path); a.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.command=='inspect': inspect(args.dataset,args.reports,args.out)
    elif args.command=='evaluate': evaluate(args.synthetic,args.out)
    else: evaluate_reference(args.synthetic,args.out)

if __name__=='__main__': main()
