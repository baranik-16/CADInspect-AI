"""Local inspection service. Immutable dataset snapshots and one inference worker."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from threading import Lock, BoundedSemaphore
import hashlib
import json
import logging
import pickle
import shutil
import uuid
from PIL import Image
from backend.api.schemas import RunRequest
from backend.api.store import Store, encode, now
from backend.inspection.ingestion.dataset_loader import dataset_root, discover
from backend.inspection.ingestion.mask_decoder import decode_mask
from backend.inspection.components.extractor import extract_components
from backend.inspection.pipeline import run

LOG = logging.getLogger(__name__)
MAX_UPLOAD = 256 * 1024**2
MAX_PIXELS = 25_000_000


def safe_path(root, relative):
    root = root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Path escapes allowed storage')
    return path


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def inventory(source):
    result = []
    with dataset_root(source) as root:
        for a in discover(root):
            with Image.open(a.cad) as im:
                size = im.size
                im.verify()
            if size[0]*size[1] > MAX_PIXELS:
                raise ValueError('Image exceeds 25 million pixel limit')
            for path in (a.mask,*a.real_images):
                with Image.open(path) as im:
                    if im.size != size:
                        raise ValueError('CAD, mask and photo dimensions must match')
                    im.verify()
            ids = decode_mask(a.mask)
            specs = extract_components(ids,a.specs)
            result.append({'assembly_id':a.assembly_id,'width':size[0],'height':size[1],
                           'images':[p.name for p in a.real_images], 'warnings':list(a.warnings),
                           'components':[asdict(c) for c in specs]})
    if not result or len(result)>50 or sum(len(a['images']) for a in result)>100:
        raise ValueError('Dataset must contain 1–50 assemblies and at most 100 photos')
    if len({a['assembly_id'] for a in result}) != len(result):
        raise ValueError('Duplicate assembly identifier')
    return result

class Service:
    def __init__(self, project, storage):
        self.project = project.resolve(); self.root = storage.resolve()
        self.root.mkdir(parents=True,exist_ok=True)
        for name in ('datasets','runs','incoming'): (self.root/name).mkdir(exist_ok=True)
        self.store = Store(self.root/'catalog.sqlite3'); self.store.recover()
        self.executor = ThreadPoolExecutor(max_workers=1,thread_name_prefix='inspection')
        self.slots = BoundedSemaphore(4)
        self.register_lock = Lock()
        self.vision = None; self.vision_device = None; self.shadow = None

    def close(self):
        self.executor.shutdown(wait=True)

    def register(self, source, name):
        if not source.is_file() or source.stat().st_size > MAX_UPLOAD:
            raise ValueError('ZIP required; maximum compressed size is 256 MiB')
        # Hash the copied bytes, not a mutable original source path.
        temp = self.root/'incoming'/f'{uuid.uuid4().hex}.zip'
        try:
            shutil.copyfile(source,temp)
            if temp.stat().st_size > MAX_UPLOAD: raise ValueError('ZIP too large')
            with temp.open('rb') as f: key = hashlib.file_digest(f,'sha256').hexdigest()
            with self.register_lock:
                old = next(iter(self.store.datasets(key)),None)
                dest = self.root/'datasets'/f'{key}.zip'
                if old:
                    if not dest.is_file():
                        temp.replace(dest)
                    return old
                data = inventory(temp)
                temp.replace(dest)
                created = now()
                self.store.execute('INSERT INTO datasets VALUES (?,?,?,?)',(key,name,encode(data),created))
                return {'id':key,'name':name,'inventory':data,'created_at':created}
        finally:
            temp.unlink(missing_ok=True)

    def submit(self, req:RunRequest):
        ds = next(iter(self.store.datasets(req.dataset_id)),None)
        if ds is None: raise KeyError('Unknown dataset')
        images = {a['assembly_id']:a['images'] for a in ds['inventory']}
        if any(k not in images or v not in images[k] for k,v in req.references.items()):
            raise ValueError('Reference must be a photo in the selected assembly')
        if not self.slots.acquire(blocking=False): raise OverflowError('Inspection queue full')
        key = uuid.uuid4().hex
        try:
            self.store.enqueue(key,req.dataset_id,req.profile,req.model_dump(),sum(map(len,images.values())))
            try:
                self.executor.submit(self.work,key,req)
            except RuntimeError as exc:
                self.store.fail(key,'Inspection worker is unavailable',stage='submission_failed')
                raise OverflowError('Inspection worker is unavailable') from exc
        except Exception:
            self.slots.release(); raise
        return self.store.runs(key)[0]

    @property
    def model_path(self):
        return self.project/'outputs/phase4_ml/logistic.joblib'

    def engine(self, device):
        # One cached device at a time. Reuse DINO and SAM across both profiles.
        from backend.inspection.detectors.vision import VisionEngine
        if self.vision_device != device:
            self.vision = None; self.vision_device = device
        if self.vision is None: self.vision = VisionEngine(device,False,True)
        return self.vision

    def segmenter(self, device):
        from backend.inspection.detectors.vision import SamSegmenter
        vision = self.engine(device)
        if vision.sam is None: vision.sam = SamSegmenter(vision.device,True)
        return vision.sam

    def work(self, key, req):
        try:
            self.store.set_stage(key,'inspection')
            source = self.root/'datasets'/f'{req.dataset_id}.zip'
            dest = self.root/'runs'/key; reports = dest/'inspection'
            vision = agent = None
            if req.profile=='exhaustive':
                vision = self.engine(req.device); self.segmenter(req.device)
            elif req.profile=='adaptive':
                from backend.inspection.agents.supervisor import Supervisor, ShadowModel
                if self.shadow is None and self.model_path.is_file():
                    try:
                        self.shadow = ShadowModel(self.model_path)
                    except (ValueError, KeyError, TypeError, OSError, ImportError, EOFError, pickle.UnpicklingError):
                        LOG.warning('Optional shadow model could not be loaded; using structural evidence',exc_info=True)
                # DINO-only view shares the encoder but never runs SAM implicitly.
                def dino_only():
                    import copy
                    v = copy.copy(self.engine(req.device)); v.sam = None
                    return v
                agent = Supervisor(self.shadow,dino_only,lambda:self.segmenter(req.device),req.agent_budget,'langgraph')
            rows=[]
            with dataset_root(source) as root:
                def progress(count):
                    self.store.advance(key,count)

                summary = run(root,reports,req.references,vision=vision,fusion=req.profile=='exhaustive',
                              agent=agent,progress=progress)
                if req.geometry or req.profile=='exhaustive':
                    self.store.set_stage(key,'geometry')
                    from research.phase6 import inspect
                    inspect(root,reports,dest/'geometry',progress=progress)
                self.store.set_stage(key,'persisting')
                assemblies = {a.assembly_id:a for a in discover(root)}
                for idx, rec in enumerate(summary,1):
                    image_id = f'{idx:04d}'; rel = rec['output_folder']; folder = safe_path(reports,rel)
                    geo = safe_path(dest/'geometry',rel)
                    a=assemblies[rec['assembly_id']]; photo=next(p for p in a.real_images if p.name==rec['image'])
                    # Original views for a synchronized workstation; convert to PNG.
                    for name,path in [('cad_original.png',a.cad),('real_original.png',photo),('stencil.png',a.mask)]:
                        if path.suffix.lower()=='.png':
                            shutil.copyfile(path,folder/name)
                        else:
                            with Image.open(path) as im: im.save(folder/name,compress_level=1)
                    report=read_json(folder/'inspection.json')
                    rec['image_id']=image_id; report['image_id']=image_id
                    rows.append((image_id,report,read_json(geo/'geometry.json'),read_json(folder/'agent_trace.json'),read_json(folder/'assembly_graph.json')))
                    progress(idx)
            self.store.complete(key,summary,rows)
            LOG.info('Inspection %s completed',key)
        except Exception as exc:
            LOG.exception('Inspection %s failed',key)
            self.store.fail(key,f'{type(exc).__name__}: {str(exc)[:500]}')
        finally:
            self.slots.release()
