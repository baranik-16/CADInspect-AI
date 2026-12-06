"""Prediction-blind visual review and strict presence evaluation for the supplied ZIP."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter
from PIL import Image, ImageDraw
from backend.inspection.ingestion.dataset_loader import dataset_root, discover
from backend.inspection.ingestion.mask_decoder import decode_mask
from backend.inspection.components.extractor import extract_components

LABELS = {'PENDING', 'PRESENT', 'MISSING', 'UNSURE', 'NOT_VISIBLE'}
KEY = ('assembly_id', 'image', 'stencil_id')

def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def write_csv(path, rows):
    if not rows: raise ValueError('No rows')
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def key(row): return (row['assembly_id'],row['image'],int(row['stencil_id']))

def prepare(source, out):
    if not source.is_file(): raise ValueError('Use the original ZIP to bind review to a dataset snapshot')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'labels.csv').exists(): raise ValueError('Review already exists; choose a new output directory to preserve labels')
    rows=[]; sha=digest(source)
    with dataset_root(source) as root:
        for ai,a in enumerate(discover(root),1):
            ids=decode_mask(a.mask); geometry=extract_components(ids,a.specs)
            with Image.open(a.cad) as cad:
                for ii,p in enumerate(a.real_images,1):
                    with Image.open(p) as real:
                        for g in geometry:
                            filename=''
                            if g.bbox_xywh:
                                x,y,w,h=g.bbox_xywh; pad=max(24,int(max(w,h)*.2)); box=(max(0,x-pad),max(0,y-pad),min(cad.width,x+w+pad),min(cad.height,y+h+pad))
                                pair=Image.new('RGB',(1000,540),'#202830'); draw=ImageDraw.Draw(pair)
                                for j,(im,title) in enumerate(((cad,'CAD expected region'),(real,'Physical photograph / projected region'))):
                                    crop=im.crop(box).convert('RGB'); ow,oh=crop.size; crop.thumbnail((480,475)); left=j*500+10; top=45
                                    pair.paste(crop,(left,top)); sx=crop.width/ow; sy=crop.height/oh
                                    draw.rectangle((left+(x-box[0])*sx,top+(y-box[1])*sy,left+(x+w-box[0])*sx,top+(y+h-box[1])*sy),outline='#e8b45c',width=2)
                                    draw.text((left,12),title,fill='white')
                                draw.text((10,520),f'{a.assembly_id} / {p.name} / #{g.stencil_id} {g.name}',fill='white')
                                filename=f'a{ai:02d}_i{ii:02d}_s{g.stencil_id:03d}.jpg'; pair.save(out/filename,quality=92)
                            rows.append(dict(dataset_sha256=sha,assembly_id=a.assembly_id,image=p.name,stencil_id=g.stencil_id,name=g.name,cad_visibility=g.visibility,review_image=filename,label='PENDING',reviewer='',note=''))
    write_csv(out/'labels.csv',rows)
    (out/'manifest.json').write_text(json.dumps({'dataset_sha256':sha,'keys':[list(key(r)) for r in rows]},indent=2),encoding='utf-8')
    print(f'{len(rows)} review records; no predicted labels included')

def metrics(pairs):
    counts=Counter(pairs); n=len(pairs)
    tp=counts['MISSING','MISSING']; fp=counts['PRESENT','MISSING']; fn=counts['MISSING','PRESENT']; tn=counts['PRESENT','PRESENT']; reviews=n-tp-fp-fn-tn
    missing=sum(v for (a,b),v in counts.items() if a=='MISSING')
    def ratio(a,b): return a/b if b else None
    return dict(labelled=n,missing_truth=missing,true_missing=tp,false_missing=fp,false_present=fn,true_present=tn,abstentions=reviews,coverage=ratio(n-reviews,n),decisive_accuracy=ratio(tp+tn,n-reviews),missing_precision=ratio(tp,tp+fp),missing_recall=ratio(tp,missing),missing_f1=ratio(2*tp,missing+tp+fp),false_present_rate=ratio(fn,missing))

def evaluate(source, labels, reports, out):
    sha=digest(source); manifest=json.loads((labels.parent/'manifest.json').read_text(encoding='utf-8'))
    with labels.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    keys=[key(r) for r in rows]
    if manifest['dataset_sha256']!=sha or any(r['dataset_sha256']!=sha for r in rows) or len(set(keys))!=len(keys) or set(keys)!=set(map(tuple,manifest['keys'])): raise ValueError('Dataset or review key mismatch')
    for r in rows:
        if r['label'] not in LABELS: raise ValueError('Invalid label')
        if r['label']!='PENDING' and (not r['reviewer'].strip() or not r['note'].strip()): raise ValueError('Every reviewed record requires reviewer and note')
    eligible=[r for r in rows if r['label'] in ('PRESENT','MISSING')]
    if not eligible: raise ValueError('No independently labelled binary records; review labels.csv first')
    results=[]; details=[]
    for folder in reports:
        predictions={}
        for p in sorted(folder.rglob('inspection.json')):
            report=json.loads(p.read_text(encoding='utf-8'))
            for c in report['components']:
                k=key(dict(c,assembly_id=report['assembly_id'],image=report['image']))
                if k in predictions: raise ValueError('Duplicate report key')
                predictions[k]=c['presence']
        if set(predictions)!=set(keys): raise ValueError(f'Report key mismatch: {folder}')
        pairs=[]
        for r in eligible:
            actual=r['label']; predicted=predictions[key(r)]
            pairs.append((actual,predicted)); details.append(dict(profile=folder.name,assembly_id=r['assembly_id'],image=r['image'],stencil_id=r['stencil_id'],truth=actual,predicted=predicted))
        results.append(dict(profile=folder.name,total_review_records=len(rows),pending=sum(r['label']=='PENDING' for r in rows),unsure=sum(r['label']=='UNSURE' for r in rows),not_visible=sum(r['label']=='NOT_VISIBLE' for r in rows),**metrics(pairs)))
    out.mkdir(parents=True,exist_ok=True); write_csv(out/'metrics.csv',results); write_csv(out/'predictions.csv',details)
    print(json.dumps(results,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('prepare'); a.add_argument('dataset',type=Path); a.add_argument('--out',type=Path,required=True)
    b=sub.add_parser('evaluate'); b.add_argument('dataset',type=Path); b.add_argument('--labels',type=Path,required=True); b.add_argument('--reports',type=Path,action='append',required=True); b.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.cmd=='prepare': prepare(args.dataset,args.out)
    else: evaluate(args.dataset,args.labels,args.reports,args.out)
if __name__=='__main__': main()
