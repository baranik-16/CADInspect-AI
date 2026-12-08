"""Local FastAPI workstation API. Run with a single Uvicorn worker."""
from contextlib import asynccontextmanager
from pathlib import Path
import csv
import importlib.metadata
import re
import uuid
import zipfile
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from backend.api.schemas import LocalDataset, RunRequest, RunRecord, ReviewRequest
from backend.api.service import Service, MAX_UPLOAD, safe_path
from backend.api.store import now
from backend.copilot.service import Question, DocumentIndex, answer, local_status

PROJECT = Path(__file__).resolve().parents[2]
ORIGINS = ['http://localhost:3000','http://127.0.0.1:3000','http://localhost:8000','http://127.0.0.1:8000']
BENCHMARKS = {'fusion':'phase3_comparison.csv','ml':'phase4_comparison.csv','agent':'phase5_comparison.csv','geometry':'phase6_comparison.csv','synthetic_geometry':'phase6_reference_eval/reference_summary.csv','rl':'phase10_comparison.csv','real_review':'phase11_eval/metrics.csv'}
ARTIFACT = re.compile(r'(?:cad_original|real_original|stencil|cad_inspection|real_inspection)\.png|vision/[1-9][0-9]{0,2}/(?:cad_crop|real_crop|expected_mask|candidate_mask|feature_distance)\.png|geometry/[1-9][0-9]{0,2}_geometry\.png')


def create_app(project=PROJECT, storage=None):
    project=Path(project).resolve(); storage=Path(storage or project/'outputs/api')
    @asynccontextmanager
    async def lifespan(app):
        app.state.service=Service(project,storage)
        app.state.document_index=DocumentIndex(project/'docs')
        try: yield
        finally: await run_in_threadpool(app.state.service.close)

    app=FastAPI(title='CADInspect AI',version='0.7.0',description='Local CAD-guided inspection and provisional geometry. No certified metrology.',lifespan=lifespan)
    app.add_middleware(CORSMiddleware,allow_origins=ORIGINS,allow_methods=['GET','POST'],allow_headers=['Content-Type'],allow_credentials=False)
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1','testserver'])

    @app.middleware('http')
    async def origin_guard(request,call_next):
        if request.method=='POST' and request.headers.get('origin') not in (None,*ORIGINS):
            return JSONResponse({'detail':'Origin not allowed'},status_code=403)
        return await call_next(request)

    def svc(): return app.state.service
    def run_record(key):
        rows=svc().store.runs(key)
        if not rows: raise HTTPException(404,'Run not found')
        return rows[0]
    def completed(key):
        r=run_record(key)
        if r['status']!='completed': raise HTTPException(409,'Run is not completed')
        return r
    def image_record(key,image_id):
        completed(key); rows=svc().store.images(key,image_id)
        if not rows: raise HTTPException(404,'Image not found')
        return rows[0]
    def dataset_record(key):
        d=next(iter(svc().store.datasets(key)),None)
        if d is None: raise HTTPException(404,'Dataset not found')
        return d
    def register(source,name):
        try: return svc().register(source,name)
        except (ValueError,OSError,TypeError,KeyError,zipfile.BadZipFile) as exc: raise HTTPException(422,f'Invalid dataset: {str(exc)[:400]}') from exc

    @app.get('/api/health')
    def health(): return {'status':'ok','version':'0.7.0','storage':'sqlite','worker_count':1}

    @app.get('/api/system')
    def system():
        packages={}
        for name in ('torch','transformers','langgraph','scikit-learn','fastapi','opencv-python-headless'):
            try: packages[name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError: packages[name]=None
        gpu={'available':False,'name':None}
        try:
            import torch
            if torch.cuda.is_available(): gpu={'available':True,'name':torch.cuda.get_device_name(0),'vram_bytes':torch.cuda.get_device_properties(0).total_memory}
        except (ImportError,RuntimeError,OSError): pass
        return {'packages':packages,'gpu':gpu,'shadow_model_exists':svc().model_path.is_file(),'vision_policy':'cached checkpoints only','cached_device':svc().vision_device,'vision_loaded':svc().vision is not None,'sam_loaded':svc().vision is not None and svc().vision.sam is not None,'profiles':['classical','adaptive','exhaustive']}

    @app.get('/api/datasets/local')
    def local_datasets():
        folder=project/'datasets'; return [{'filename':p.name,'bytes':p.stat().st_size} for p in sorted(folder.glob('*.zip')) if p.is_file() and not p.is_symlink()]

    @app.post('/api/datasets/register',status_code=201)
    def register_local(body:LocalDataset):
        try: path=safe_path(project/'datasets',body.filename)
        except ValueError: raise HTTPException(400,'Invalid filename')
        if not path.is_file(): raise HTTPException(404,'Local ZIP not found')
        return register(path,body.filename)

    @app.post('/api/datasets/upload',status_code=201)
    async def upload(request:Request,filename:str='dataset.zip'):
        if not re.fullmatch(r'[^/\\:]{1,236}\.zip',filename): raise HTTPException(422,'ZIP filename required')
        if request.headers.get('content-type','').split(';')[0] not in ('application/zip','application/octet-stream'): raise HTTPException(415,'Send raw ZIP bytes')
        path=svc().root/'incoming'/f'{uuid.uuid4().hex}.zip'; count=0
        try:
            with path.open('xb') as f:
                async for chunk in request.stream():
                    count+=len(chunk)
                    if count>MAX_UPLOAD: raise HTTPException(413,'ZIP exceeds 256 MiB')
                    f.write(chunk)
            return await run_in_threadpool(register,path,filename)
        finally: path.unlink(missing_ok=True)

    @app.get('/api/datasets')
    def datasets(): return svc().store.datasets()

    @app.get('/api/datasets/{key}')
    def dataset(key:str): return dataset_record(key)

    @app.get('/api/datasets/{key}/inventory')
    def get_inventory(key:str): return dataset_record(key)['inventory']

    @app.post('/api/runs',status_code=202,response_model=RunRecord)
    def submit(body:RunRequest):
        try: return svc().submit(body)
        except KeyError: raise HTTPException(404,'Dataset not found')
        except ValueError as exc: raise HTTPException(422,str(exc))
        except OverflowError as exc: raise HTTPException(429,str(exc))

    @app.get('/api/runs',response_model=list[RunRecord])
    def runs(): return svc().store.runs()

    @app.get('/api/runs/{key}',response_model=RunRecord)
    def detail(key:str): return run_record(key)

    @app.get('/api/runs/{key}/images')
    def images(key:str): return completed(key)['summary']

    @app.get('/api/runs/{key}/images/{image_id}')
    def image_detail(key:str,image_id:str): return image_record(key,image_id)

    @app.get('/api/runs/{key}/images/{image_id}/components/{stencil_id}')
    def component(key:str,image_id:str,stencil_id:int):
        item=image_record(key,image_id)
        row=next((r for r in item['report']['components'] if r['stencil_id']==stencil_id),None)
        if row is None: raise HTTPException(404,'Component not found')
        geometry=next((r for r in item['geometry'] or [] if r['stencil_id']==stencil_id),None)
        reviews=svc().store.query('SELECT * FROM reviews WHERE run_id=? AND image_id=? AND stencil_id=? ORDER BY id',(key,image_id,stencil_id))
        return {'component':row,'geometry':geometry,'reviews':reviews}

    @app.post('/api/runs/{key}/images/{image_id}/components/{stencil_id}/reviews',status_code=201)
    def review(key:str,image_id:str,stencil_id:int,body:ReviewRequest):
        component(key,image_id,stencil_id)
        row_id=svc().store.execute('INSERT INTO reviews(run_id,image_id,stencil_id,decision,reviewer,note,created_at) VALUES (?,?,?,?,?,?,?)',(key,image_id,stencil_id,body.decision,body.reviewer,body.note,now()))
        return svc().store.query('SELECT * FROM reviews WHERE id=?',(row_id,))[0]

    @app.get('/api/runs/{key}/images/{image_id}/geometry')
    def geometry(key:str,image_id:str): return image_record(key,image_id)['geometry']

    @app.get('/api/runs/{key}/images/{image_id}/trace')
    def trace(key:str,image_id:str): return image_record(key,image_id)['trace']

    @app.get('/api/runs/{key}/images/{image_id}/artifacts')
    def artifacts(key:str,image_id:str):
        item=image_record(key,image_id); root=svc().root/'runs'/key; rel=item['report']['output_folder']; folder=safe_path(root/'inspection',rel)
        names=[p.relative_to(folder).as_posix() for p in folder.rglob('*.png') if p.is_file()]
        names.extend('geometry/'+p.name for p in safe_path(root/'geometry',rel).glob('*.png'))
        return sorted(n for n in names if ARTIFACT.fullmatch(n))

    @app.get('/api/runs/{key}/images/{image_id}/artifacts/{name:path}')
    def artifact(key:str,image_id:str,name:str):
        item=image_record(key,image_id)
        if not ARTIFACT.fullmatch(name): raise HTTPException(404,'Artifact not available')
        root=svc().root/'runs'/key; rel=item['report']['output_folder']
        folder=safe_path(root/('geometry' if name.startswith('geometry/') else 'inspection'),rel)
        path=safe_path(folder,name.removeprefix('geometry/') if name.startswith('geometry/') else name)
        if not path.is_file(): raise HTTPException(404,'Artifact not available')
        return FileResponse(path,media_type='image/png',headers={'Cache-Control':'private, no-store','X-Content-Type-Options':'nosniff'})

    @app.get('/api/runs/{key}/report')
    def report(key:str):
        r=completed(key); return {'run':r,'images':svc().store.images(key),'reviews':svc().store.query('SELECT * FROM reviews WHERE run_id=? ORDER BY id',(key,)),'limitations':['Provisional image-space geometry; identity and physical calibration unverified','Experimental model scores are not calibrated probabilities','Not visible is not missing']}

    @app.get('/api/benchmarks')
    def benchmarks():
        result={}
        for name,rel in BENCHMARKS.items():
            p=project/'outputs'/rel
            if p.is_file():
                with p.open(encoding='utf-8-sig',newline='') as f: result[name]=list(csv.DictReader(f))
            else: result[name]=None
        return result
    @app.post('/api/copilot/ask')
    def copilot(body:Question):
        try: return answer(svc().store,project,app.state.document_index,body)
        except LookupError as exc: raise HTTPException(404,str(exc))

    @app.get('/api/copilot/status')
    def copilot_status():
        status = local_status()
        return {'document_chunks':len(app.state.document_index.chunks),'local_model_configured':status['configured'],
                'local_model':status,'retrieval':'SQLite + lexical and latent semantic document retrieval','read_only':True}
    return app

app=create_app()
