"""Reproducible, assembly-held-out synthetic fastener inspection experiments.

Source approval is separate from synthetic labels. No generated label depends on
an inspection prediction. Models are research-only; they never change live decisions.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from backend.inspection.ingestion.dataset_loader import dataset_root, discover
from backend.inspection.ingestion.mask_decoder import decode_mask, load_image
from backend.inspection.components.extractor import extract_components
from backend.inspection.registration.alignment import register, project_ids, project_cad
from backend.inspection.detectors.classical_cv import inspect_component, inspect_components
from backend.inspection.fusion.decision_engine import decide

CORE = ('edge_support', 'interior_range', 'interior_std', 'median_contrast',
        'highlight_contrast', 'dominant_fraction', 'valid_fraction')
NEURAL = ('aligned_cosine', 'local_cosine', 'sam_expected_iou', 'sam_area_ratio')
HEAD = ('edge_sectors', 'core_median_contrast', 'core_highlight_contrast')
DEFECTS = ('normal', 'removed', 'dark_hole', 'displaced', 'resized', 'rotated',
           'occluded', 'appearance', 'blur', 'lighting')
STRESS_CONTROLS = {'rimmed_hole': 'MISSING', 'cast_shadow': 'PRESENT'}
BINARY = {'normal': 'PRESENT', 'removed': 'MISSING', 'dark_hole': 'MISSING',
          'appearance': 'PRESENT', 'blur': 'PRESENT', 'lighting': 'PRESENT'}


def write_csv(path, rows):
    if not rows: raise ValueError(f'No records for {path}')
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def sources(dataset, selections, provenance=None):
    """Yield approved source images and measured registration/evidence."""
    with dataset_root(dataset) as root:
        assemblies = {a.assembly_id: a for a in discover(root)}
        for key, filename in selections:
            a = assemblies.get(key)
            p = next((photo for photo in a.real_images if photo.name == filename), None) if a else None
            if p is None:
                raise ValueError(f'Unknown source assembly or image: {key}/{filename}')
            if provenance is not None:
                provenance.append({'assembly': key, 'image': filename,
                                   **{f'{kind}_sha256': sha256(path) for kind, path in
                                      [('photo', p), ('cad', a.cad), ('stencil', a.mask), ('mapping', a.mapping)]}})
            ids = decode_mask(a.mask); cad, _ = load_image(a.cad); real, valid = load_image(p)
            alignment = register(ids, real, valid)
            if not alignment.accepted: raise ValueError(f'Registration rejected: {key}/{filename}')
            projected = project_ids(ids, alignment)
            cad = project_cad(cad, alignment)
            comps = extract_components(ids, a.specs)
            evidence = inspect_components(projected, real, valid, comps, area_scale=alignment.area_scale)
            yield key, filename, cad, real, valid, projected, comps, evidence, alignment


def prepare(dataset, selections, out):
    out.mkdir(parents=True, exist_ok=True); rows=[]
    if (out/'sources.csv').exists(): raise ValueError('Source manifest already exists; use a new review directory')
    for group, image, cad, real, valid, ids, comps, ev, alignment in sources(dataset, selections):
        for c,e in zip(comps,ev):
            if e.category not in ('bolt','nut','washer') or e.quality_issue or not e.bbox_xywh: continue
            x,y,w,h=e.bbox_xywh
            if min(w,h)<32 or max(w,h)>600 or e.dominant_fraction<.95: continue
            if not valid[y:y+h,x:x+w].all(): continue
            baseline=decide(c,e,ev,alignment).presence
            ident=hashlib.sha256(f'{group}/{image}/{c.stencil_id}'.encode()).hexdigest()[:16]
            folder=out/'review'; folder.mkdir(exist_ok=True)
            Image.fromarray(real[y:y+h,x:x+w]).save(folder/f'{ident}_real.png')
            Image.fromarray(cad[y:y+h,x:x+w]).save(folder/f'{ident}_cad.png')
            rows.append(dict(assembly=group,image=image,stencil_id=c.stencil_id,name=c.name,
                             source_id=ident,baseline_prediction=baseline,approved='PENDING',review_note=''))
    write_csv(out/'sources.csv',rows)
    print(f'{len(rows)} source candidates; review crops and set approved=YES for confirmed present parts.')


def transform(image, mask, kind, rng):
    """Transform a single component crop. Returned mask is synthetic, not observed truth."""
    if kind in STRESS_CONTROLS:
        if not mask.any():
            raise ValueError('Invalid defect or empty mask')
        return stress_control(image, mask, kind, rng)
    if kind not in DEFECTS or not mask.any(): raise ValueError('Invalid defect or empty mask')
    m=mask.astype(np.uint8); out=image.copy(); observed=mask.copy(); params={}
    y,x=np.nonzero(mask); w=int(np.ptp(x)+1); h=int(np.ptp(y)+1)
    if kind in ('removed','dark_hole','displaced','resized','rotated'):
        erase=cv2.dilate(m,np.ones((3,3),np.uint8))
        radius=int(rng.integers(2,5)); out=cv2.inpaint(out,erase,radius,cv2.INPAINT_TELEA if rng.random()<.5 else cv2.INPAINT_NS)
        params['inpaint_radius']=radius
        observed=np.zeros_like(mask)
        if kind=='dark_hole':
            factor=float(rng.uniform(.35,.7)); out[mask]=(out[mask]*factor).astype(np.uint8); params['dark_factor']=factor
        if kind in ('displaced','resized','rotated'):
            angle=float(rng.choice([-1,1])*rng.uniform(15,45)) if kind=='rotated' else 0.
            scale=float(rng.uniform(.65,.85)) if kind=='resized' else 1.
            dx=float(rng.choice([-1,1])*w*.45) if kind=='displaced' else 0.
            dy=float(rng.choice([-1,1])*h*.2) if kind=='displaced' else 0.
            mat=cv2.getRotationMatrix2D((float(x.mean()),float(y.mean())),angle,scale); mat[:,2]+=[dx,dy]
            size=(image.shape[1],image.shape[0]); observed=cv2.warpAffine(m,mat,size,flags=cv2.INTER_NEAREST).astype(bool)
            moved=cv2.warpAffine(image,mat,size,flags=cv2.INTER_LINEAR)
            out[observed]=moved[observed]; params.update(angle=angle,scale=scale,dx=dx,dy=dy,matrix=mat.tolist())
    elif kind=='occluded':
        cutoff=int(x.min()+w*rng.uniform(.35,.65)); cover=np.indices(mask.shape)[1]<=cutoff
        cover &= (np.indices(mask.shape)[0]>=y.min()) & (np.indices(mask.shape)[0]<=y.max()) & (np.indices(mask.shape)[1]>=x.min())
        out[cover]=np.median(image[~mask],axis=0).astype(np.uint8); observed=mask&~cover; params['cutoff_x']=cutoff
    elif kind=='appearance':
        gain=float(rng.uniform(.55,1.35)); out[mask]=np.clip(out[mask]*gain,0,255).astype(np.uint8); params['gain']=gain
    elif kind=='blur':
        k=int(rng.choice([3,5,7])); out=cv2.GaussianBlur(out,(k,k),0); params['kernel']=k
    elif kind=='lighting':
        gain=float(rng.uniform(.55,1.4)); offset=float(rng.uniform(-15,15)); out=np.clip(out.astype(float)*gain+offset,0,255).astype(np.uint8); params.update(gain=gain,offset=offset)
    return out,observed,params


def stress_control(image, mask, kind, rng):
    y, x = np.nonzero(mask)
    angle = float(rng.uniform(0, 2*np.pi))
    yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
    radius = max(1., min(np.ptp(x)+1, np.ptp(y)+1)/2)
    direction = ((xx-x.mean())*np.cos(angle) + (yy-y.mean())*np.sin(angle))/radius
    if kind == 'cast_shadow':
        # Darken one side continuously while retaining the actual head and context.
        opacity = float(rng.uniform(.44, .72))
        gain = 1 - opacity*np.clip((direction+.25)/.8, 0, 1)
        return np.rint(image*gain[..., None]).astype(np.uint8), mask.copy(), {'azimuth_rad': angle, 'opacity': opacity}

    # Model a recessed opening with a dark interior and a lit sector of its lip.
    background, _, params = transform(image, mask, 'removed', rng)
    depth = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)/radius
    width = float(rng.uniform(.14, .26))
    recess = float(rng.uniform(.30, .55))
    rim_light = float(rng.uniform(.20, .48))
    lip = np.clip(1-depth/width, 0, 1)*np.clip(.55+direction, 0, 1)
    colour = background.astype(np.float32)*recess
    colour += (255-colour)*(rim_light*lip[..., None])
    background[mask] = np.rint(colour[mask]).astype(np.uint8)
    return background, np.zeros_like(mask), {
        **params, 'azimuth_rad': angle, 'relative_lip_width': width, 'recess_gain': recess, 'rim_light': rim_light,
    }


def feature_row(e, vision=None):
    v=vision or {}; sam=v.get('sam') or {}
    return {**{k:getattr(e,k) for k in CORE},'aligned_cosine':v.get('aligned_cosine'),
            'local_cosine':v.get('local_cosine'),'sam_expected_iou':sam.get('expected_iou'),'sam_area_ratio':sam.get('area_ratio')}


def selected_sources(manifest, provisional):
    selected = {}
    ids = set()
    identities = set()
    for row in read_csv(manifest):
        approval = row['approved'].strip().upper()
        if approval not in ('YES', 'NO', 'PENDING'):
            raise ValueError('Source approval must be YES, NO or PENDING')
        key = (row['assembly'], row['image'], int(row['stencil_id']))
        identity = (key[0].casefold(), key[1].casefold(), key[2])
        source_id = row['source_id']
        if (not source_id or not source_id.isascii()
                or any(not (character.isalnum() or character in '_-') for character in source_id)):
            raise ValueError('Source ID must be a safe local filename stem')
        if not 1 <= key[2] <= 255 or identity in identities or source_id.casefold() in ids:
            raise ValueError('Invalid stencil ID, duplicate source identity or duplicate source ID')
        identities.add(identity)
        ids.add(source_id.casefold())
        if approval == 'YES' or (provisional and approval == 'PENDING' and row['baseline_prediction'] == 'PRESENT'):
            selected.setdefault(key[:2], {})[key[2]] = row
    return selected


def generate(dataset, manifest, out, repeats=4, seed=42, vision=None, provisional=False, *, stress_controls=False):
    if repeats<1 or repeats>100: raise ValueError('repeats must be 1–100')
    selected = selected_sources(manifest, provisional)
    if not selected: raise ValueError('Approve source crops first or explicitly use --provisional for exploratory evaluation')
    keys=sorted(selected)
    if len({k[0] for k in keys})<2: raise ValueError('Need approved sources from at least two assemblies')
    if (out/'samples').exists(): raise ValueError('Use a new output directory to avoid mixing generated datasets')
    if any((out/name).exists() for name in ('features.csv', 'manifest.json')):
        raise ValueError('Use a new output directory to preserve the previous experiment')
    out.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(seed); records=[]; metadata=[]
    started = perf_counter()
    extraction_seconds = Counter()
    provenance = []
    for group,image,cad,real,valid,ids,comps,ev,alignment in sources(dataset,keys,provenance):
        by_id = selected[group, image]
        unknown = set(by_id) - {c.stencil_id for c in comps}
        if unknown:
            raise ValueError(f'Source manifest refers to absent stencil IDs: {sorted(unknown)}')
        if any(by_id[c.stencil_id]['name'] != c.name for c in comps if c.stencil_id in by_id):
            raise ValueError('Source manifest component name does not match the dataset')
        ablated_peers = [replace(e, **dict.fromkeys(HEAD)) for e in ev] if stress_controls else []
        for c,e in zip(comps,ev):
            if c.stencil_id not in by_id: continue
            src=by_id[c.stencil_id]
            if e.quality_issue or not e.bbox_xywh: raise ValueError('Approved source no longer passes quality gate')
            x,y,w,h=e.bbox_xywh; pad=max(32,max(w,h)); l=max(0,x-pad); t=max(0,y-pad); r=min(ids.shape[1],x+w+pad); b=min(ids.shape[0],y+h+pad)
            grid=ids[t:b,l:r].copy(); mask=grid==c.stencil_id
            # Use the same dominant-region definition as the live detector.
            _,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8)); mask=labels==(1+np.argmax(stats[1:,4])); grid[(grid==c.stencil_id)&~mask]=0
            original=real[t:b,l:r]; local_valid=valid[t:b,l:r]; local_cad=cad[t:b,l:r]
            if not local_valid[mask].all(): raise ValueError('Approved source contains invalid pixels')
            local_c=replace(c,pixel_area=int(mask.sum()),bbox_xywh=(x-l,y-t,w,h))
            for kind in (*DEFECTS, *STRESS_CONTROLS) if stress_controls else DEFECTS:
                for rep in range(1 if kind=='normal' else repeats):
                    if kind in STRESS_CONTROLS:
                        sample_seed = int.from_bytes(hashlib.sha256(f'{seed}/{src["source_id"]}/{kind}/{rep}'.encode()).digest()[:4])
                    else:
                        sample_seed = int(rng.integers(0, 2**32))
                    modified,observed,params=transform(original,mask,kind,np.random.default_rng(sample_seed))
                    sid=f'{src["source_id"]}_{kind}_{rep:03d}'; folder=out/'samples'/sid; folder.mkdir(parents=True)
                    for name,arr in [('real',modified),('cad',local_cad),('expected_mask',mask.astype(np.uint8)*255),('synthetic_mask',observed.astype(np.uint8)*255)]: Image.fromarray(arr).save(folder/f'{name}.png', compress_level=1)
                    local_started = perf_counter()
                    current=replace(inspect_component(grid,modified,local_valid,local_c),dominant_fraction=e.dominant_fraction)
                    # Frozen source-peer context is an experimental local comparator, not a full-image rerun.
                    peers=[p for p in ev if p.stencil_id!=c.stencil_id]
                    baseline=decide(local_c,current,[current]+peers,alignment).presence
                    controls = {}
                    if stress_controls:
                        stripped = replace(current, **dict.fromkeys(HEAD))
                        no_head = decide(local_c,stripped,[stripped]+[p for p in ablated_peers if p.stencil_id != c.stencil_id],alignment)
                        controls = {'baseline_without_head': no_head.presence,
                                    **{field: getattr(current, field) for field in HEAD}}
                    extraction_seconds['classical'] += perf_counter() - local_started
                    local_started = perf_counter()
                    neural=vision.inspect(local_cad,modified,grid,local_valid,current,folder/'vision') if vision else None
                    if vision:
                        extraction_seconds['vision_with_artifacts'] += perf_counter() - local_started
                    approved=src['approved'].strip().upper()=='YES'
                    label = STRESS_CONTROLS.get(kind, BINARY.get(kind, ''))
                    row=dict(sample_id=sid,assembly=group,source_image=image,source_id=src['source_id'],stencil_id=c.stencil_id,defect=kind,label=label,source_approval='MANUAL' if approved else 'PROVISIONAL',baseline_prediction=baseline,quality_issue=current.quality_issue or '',**feature_row(current,neural),**controls)
                    records.append(row); metadata.append({**row,'seed':sample_seed,'origin_xy':[l,t],'expected_bbox_xywh':[x,y,w,h],'parameters':params,'synthetic_mask_is_approximate':True,'synthetic_physical_presence':label or 'PRESENT'})
            print(f'Generated {group}/{image} component {c.stencil_id}',flush=True)
    write_csv(out/'features.csv',records)
    dump(out/'manifest.json', {'revision':'phase4-provenance-v2','seed':seed,'repeats':repeats,
                              'stress_controls':stress_controls, 'provisional_sources_allowed':provisional,
                              'dataset_archive_sha256':sha256(dataset) if dataset.is_file() else None,
                              'source_manifest_sha256':sha256(manifest), 'source_assets':provenance,
                              'features_sha256':sha256(out/'features.csv'),
                              'vision':vision.metadata() if vision else None,
                              'elapsed_seconds':round(perf_counter()-started, 3),
                              'extraction_seconds':dict(extraction_seconds), 'records':metadata})
    print(f'{len(records)} scenarios; {dict(Counter(r["label"] or "geometry/review" for r in records))}')


def numeric(rows, fields):
    return np.array([[float(r[k]) if r.get(k) not in ('',None) else np.nan for k in fields] for r in rows],dtype=float)


def logistic_model(seed):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True),
                         StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=1000, random_state=seed))


def train(features, out, seed=42):
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, balanced_accuracy_score
    from xgboost import XGBClassifier
    import joblib
    rows=[r for r in read_csv(features) if r['label'] in ('PRESENT','MISSING') and not r['quality_issue']
          and r.get('defect') not in STRESS_CONTROLS]
    if not rows: raise ValueError('No eligible binary training rows')
    fields=[k for k in CORE+NEURAL if any(r.get(k) not in ('',None) for r in rows)]
    X=numeric(rows,fields); y=np.array([int(r['label']=='MISSING') for r in rows]); groups=np.array([r['assembly'] for r in rows]); out.mkdir(parents=True,exist_ok=True)
    if len(set(groups))<2: raise ValueError('Need at least two distinct assembly groups')
    factories={'logistic':lambda:logistic_model(seed),
               'random_forest':lambda:make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),RandomForestClassifier(n_estimators=150,min_samples_leaf=2,class_weight='balanced',random_state=seed,n_jobs=2)),
               'xgboost':lambda:make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.08,random_state=seed,n_jobs=2,eval_metric='logloss'))}
    def metrics(actual,pred):
        p,r,f,_=precision_recall_fscore_support(actual,pred,average='binary',zero_division=0)
        return dict(accuracy=float(accuracy_score(actual,pred)),balanced_accuracy=float(balanced_accuracy_score(actual,pred)),missing_precision=float(p),missing_recall=float(r),missing_f1=float(f),confusion_matrix=confusion_matrix(actual,pred,labels=[0,1]).tolist())
    reports=[]; predictions=[]; importances=[]
    for name,factory in factories.items():
        for tr,te in LeaveOneGroupOut().split(X,y,groups):
            if len(set(y[tr]))<2 or len(set(y[te]))<2: raise ValueError('Each held-out assembly and training set needs both classes')
            model=factory(); model.fit(X[tr],y[tr]); pred=model.predict(X[te]); held=str(groups[te][0])
            reports.append(dict(model=name,held_out=held,train_count=len(tr),test_count=len(te),coverage=1.,**metrics(y[te],pred)))
            for idx,p in zip(te,pred): predictions.append(dict(model=name,held_out=held,sample_id=rows[idx]['sample_id'],actual=rows[idx]['label'],predicted='MISSING' if p else 'PRESENT'))
        model=factory(); model.fit(X,y); joblib.dump({'model':model,'features':fields,'experimental':True},out/f'{name}.joblib')
        est=model.steps[-1][1]; names=model.steps[0][1].get_feature_names_out(fields); values=est.coef_[0] if hasattr(est,'coef_') else est.feature_importances_
        importances.extend(dict(model=name,feature=str(k),importance=float(v)) for k,v in zip(names,values))
    for group in sorted(set(groups)):
        ix=np.flatnonzero(groups==group); usable=[i for i in ix if rows[i]['baseline_prediction'] in ('PRESENT','MISSING')]
        if usable:
            pred=[int(rows[i]['baseline_prediction']=='MISSING') for i in usable]
            reports.append(dict(model='classical_selective',held_out=str(group),train_count=0,test_count=len(usable),coverage=len(usable)/len(ix),**metrics(y[usable],pred)))
    write_csv(out/'metrics.csv',reports); write_csv(out/'predictions.csv',predictions); write_csv(out/'feature_importance.csv',importances)
    dump(out/'evaluation.json',{'synthetic_only':True,'experimental':True,'baseline_scope':'local target evidence with frozen source peers','features':fields,'sample_count':len(rows),'groups':sorted(set(groups)),'source_approval_counts':dict(Counter(r['source_approval'] for r in rows)),'results':reports})
    plot_metrics(reports,out)
    for r in reports: print(r['model'],r['held_out'],f"F1={r['missing_f1']:.3f} coverage={r['coverage']:.3f}")



def plot_metrics(reports, out):
    """Save separate confusion matrices; rows actual, columns predicted."""
    for r in reports:
        m=np.asarray(r['confusion_matrix']); canvas=np.full((360,480,3),250,np.uint8)
        cv2.putText(canvas,r['model'],(16,29),cv2.FONT_HERSHEY_SIMPLEX,.65,(30,30,30),1,cv2.LINE_AA)
        cv2.putText(canvas,'Rows: actual | Columns: predicted',(16,55),cv2.FONT_HERSHEY_SIMPLEX,.48,(30,30,30),1,cv2.LINE_AA)
        for i,label in enumerate(('PRESENT','MISSING')):
            cv2.putText(canvas,label,(10,155+i*85),cv2.FONT_HERSHEY_SIMPLEX,.45,(30,30,30),1,cv2.LINE_AA)
            cv2.putText(canvas,label,(135+i*125,92),cv2.FONT_HERSHEY_SIMPLEX,.45,(30,30,30),1,cv2.LINE_AA)
        for i in range(2):
            for j in range(2):
                x,y=120+j*125,110+i*85; intensity=int(235-155*m[i,j]/max(1,m.max()))
                cv2.rectangle(canvas,(x,y),(x+115,y+75),(255,intensity,intensity),-1)
                cv2.putText(canvas,str(m[i,j]),(x+25,y+47),cv2.FONT_HERSHEY_SIMPLEX,.85,(20,20,30),2,cv2.LINE_AA)
        cv2.putText(canvas,f"Missing F1: {r['missing_f1']:.3f} | Coverage: {r['coverage']:.3f}",(16,330),cv2.FONT_HERSHEY_SIMPLEX,.48,(30,30,30),1,cv2.LINE_AA)
        held=hashlib.sha256(r['held_out'].encode()).hexdigest()[:8]
        Image.fromarray(canvas).save(out/f"confusion_{r['model']}_{held}.png")


def score_report(report, model_path, out):
    """Shadow-mode scores; only load a locally trained trusted joblib model."""
    import joblib
    bundle=joblib.load(model_path); fields=bundle['features']; model=bundle['model']
    rows=read_csv(report); result=[]
    for r in rows:
        vals={k:r.get('evidence_'+k) for k in CORE}
        vals.update(aligned_cosine=r.get('vision_aligned_cosine'),local_cosine=r.get('vision_local_cosine'),sam_expected_iou=r.get('sam_expected_iou'),sam_area_ratio=r.get('sam_area_ratio'))
        reason=''; score=None; predicted='SKIPPED'
        if r.get('visibility')!='VISIBLE' or r.get('evidence_quality_issue') or r.get('evidence_category') not in ('bolt','nut','washer') or any(vals.get(k) in (None,'') for k in fields):
            reason='Quality gate, unsupported component category or required feature unavailable'
        else:
            x=numeric([vals],fields); score=float(model.predict_proba(x)[0,1]); predicted='MISSING' if model.predict(x)[0] else 'PRESENT'
        result.append(dict(stencil_id=r['stencil_id'],name=r['name'],existing_presence=r['presence'],experimental_prediction=predicted,uncalibrated_missing_score=score,reason=reason))
    out.parent.mkdir(parents=True,exist_ok=True); write_csv(out,result)
    print(f'Shadow scores: {dict(Counter(r["experimental_prediction"] for r in result))}; original decisions unchanged')

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare'); a.add_argument('dataset',type=Path); a.add_argument('--source',action='append',required=True); a.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('generate'); a.add_argument('dataset',type=Path); a.add_argument('--manifest',type=Path,required=True); a.add_argument('--out',type=Path,required=True); a.add_argument('--repeats',type=int,default=4); a.add_argument('--seed',type=int,default=42); a.add_argument('--provisional',action='store_true'); a.add_argument('--vision',choices=['off','dino','dino-sam'],default='off'); a.add_argument('--device',default='auto'); a.add_argument('--offline',action='store_true')
    a.add_argument('--stress-controls',action='store_true',help='Add rimmed holes and cast shadows for held-out evaluation')
    a=sub.add_parser('train'); a.add_argument('features',type=Path); a.add_argument('--out',type=Path,required=True); a.add_argument('--seed',type=int,default=42)
    a=sub.add_parser('score'); a.add_argument('report',type=Path); a.add_argument('--model',type=Path,required=True); a.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.command=='prepare': prepare(args.dataset,[tuple(s.split('=',1)) for s in args.source],args.out)
    elif args.command=='generate':
        vision=None
        if args.vision!='off':
            from backend.inspection.detectors.vision import VisionEngine
            vision=VisionEngine(args.device,args.vision=='dino-sam',args.offline)
        generate(args.dataset,args.manifest,args.out,args.repeats,args.seed,vision,args.provisional,stress_controls=args.stress_controls)
    elif args.command=='train': train(args.features,args.out,args.seed)
    else: score_report(args.report,args.model,args.out)

if __name__=='__main__': main()
