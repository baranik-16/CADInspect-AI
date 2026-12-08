import json
import time
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient
from backend.api.main import create_app

@pytest.fixture
def setup(tmp_path):
    project=tmp_path/'project'; datasets=project/'datasets'; datasets.mkdir(parents=True)
    src=tmp_path/'assembly'; src.mkdir()
    ids=np.zeros((300,400),np.uint8); ids[60:240,80:320]=1
    im=np.zeros((*ids.shape,3),np.uint8); im[ids==1]=180
    Image.fromarray(im).save(src/'FG_00.png'); Image.fromarray(im).save(src/'BG_00.png')
    mask=np.zeros_like(im); mask[...,0]=ids; Image.fromarray(mask).save(src/'Mask_00_00.bmp')
    (src/'0000.json').write_text(json.dumps({'Mask_00_00.bmp':[{'NodeId':0,'Name':'Box','StencilValue':1},{'NodeId':0,'Name':'Hidden bolt','StencilValue':2}]}))
    archive=datasets/'sample.zip'
    with zipfile.ZipFile(archive,'w') as z:
        for p in src.iterdir(): z.write(p,'assembly/'+p.name)
    return project,archive


def registered(client):
    response=client.post('/api/datasets/register',json={'filename':'sample.zip'})
    assert response.status_code==201,response.text
    return response.json()['id']


def completed(client,dataset_id,geometry=False):
    response=client.post('/api/runs',json={'dataset_id':dataset_id,'geometry':geometry})
    assert response.status_code==202,response.text
    key=response.json()['id']
    for _ in range(300):
        r=client.get('/api/runs/'+key).json()
        if r['status'] in ('completed','failed'): break
        time.sleep(.05)
    assert r['status']=='completed',r
    return key


def test_health_and_local_inventory(setup):
    project,_=setup
    with TestClient(create_app(project)) as c:
        assert c.get('/api/health').json()['status']=='ok'
        assert c.get('/api/datasets/local').json()[0]['filename']=='sample.zip'
        key=registered(c); inv=c.get(f'/api/datasets/{key}/inventory').json()
        assert len(inv)==1 and len(inv[0]['components'])==2
        assert registered(c)==key and len(c.get('/api/datasets').json())==1


def test_upload_and_validation(setup):
    project,archive=setup
    with TestClient(create_app(project)) as c:
        assert c.post('/api/datasets/upload?filename=bad.zip',content=b'bad',headers={'Content-Type':'application/zip'}).status_code==422
        assert c.post('/api/datasets/upload',content=b'bad',headers={'Content-Type':'text/plain'}).status_code==415
        assert c.post('/api/datasets/upload?filename=sample.zip',content=archive.read_bytes(),headers={'Content-Type':'application/zip'}).status_code==201
        assert c.post('/api/datasets/register',json={'filename':'../sample.zip'}).status_code==422


def test_zip_traversal(setup):
    project,_=setup
    p=project/'datasets/bad.zip'
    with zipfile.ZipFile(p,'w') as z: z.writestr('../escape','bad')
    with TestClient(create_app(project)) as c:
        assert c.post('/api/datasets/register',json={'filename':'bad.zip'}).status_code==422


def test_run_validation(setup):
    project,_=setup
    with TestClient(create_app(project)) as c:
        key=registered(c)
        assert c.post('/api/runs',json={'dataset_id':'a'*64}).status_code==404
        assert c.post('/api/runs',json={'dataset_id':key,'agent_budget':101}).status_code==422
        assert c.post('/api/runs',json={'dataset_id':key,'references':{'assembly':'bad.png'}}).status_code==422
        assert c.post('/api/runs',json={'dataset_id':key,'model_path':'x'}).status_code==422
        response=c.post('/api/runs',json={'dataset_id':key,'profile':'adaptive','agent_budget':0})
        assert response.status_code==202
        run_id=response.json()['id']
        for _ in range(100):
            r=c.get('/api/runs/'+run_id).json()
            if r['status'] in ('completed','failed'): break
            time.sleep(.02)
        assert r['status']=='completed' and r['progress']['completed_images']==1


def test_live_run_review_artifacts_and_restart(setup,monkeypatch):
    from backend.api import service
    from research import phase6
    observed=[]
    run,inspect=service.run,phase6.inspect
    def inspected(root,*args,**kwargs):
        observed.append(('inspection',root))
        return run(root,*args,**kwargs)
    def measured(root,*args,**kwargs):
        observed.append(('geometry',root))
        return inspect(root,*args,**kwargs)
    monkeypatch.setattr(service,'run',inspected)
    monkeypatch.setattr(phase6,'inspect',measured)
    project,_=setup
    with TestClient(create_app(project)) as c:
        key=completed(c,registered(c),True)
        progress=c.get(f'/api/runs/{key}').json()['progress']
        assert progress['total_images']==progress['completed_images']==1
        assert {'inspection','geometry','persisting'}<=progress['stage_seconds'].keys()
        path=f'/api/runs/{key}/images/0001'
        item=c.get(path).json(); assert len(item['report']['components'])==2
        assert len(c.get(path+'/geometry').json())==2
        assert c.get(path+'/trace').json() is None
        assert 'real_original.png' in c.get(path+'/artifacts').json()
        assert c.get(path+'/artifacts/real_original.png').headers['content-type']=='image/png'
        assert c.get(path+'/artifacts/inspection.json').status_code==404
        assert c.get(path+'/components/999').status_code==404
        review={'decision':'PRESENT','reviewer':'QA','note':'Visual review'}
        assert c.post(path+'/components/1/reviews',json=review).status_code==201
        assert len(c.get(path+'/components/1').json()['reviews'])==1
        assert c.get(path+'/components/1').json()['component']['presence']=='PRESENT'
        assert len(c.get(f'/api/runs/{key}/report').json()['reviews'])==1
    assert [name for name,_ in observed]==['inspection','geometry']
    assert observed[0][1]==observed[1][1] and observed[0][1].suffix!='.zip'
    with TestClient(create_app(project)) as c:
        assert c.get(f'/api/runs/{key}').json()['status']=='completed'
        assert c.get(path+'/components/1').json()['reviews'][0]['reviewer']=='QA'


def test_origin_and_benchmarks(setup):
    project,_=setup
    (project/'outputs').mkdir(); (project/'outputs/phase5_comparison.csv').write_text('Experiment,RuntimeSeconds\nAdaptive,35.75\n')
    with TestClient(create_app(project)) as c:
        assert c.post('/api/datasets/register',json={'filename':'sample.zip'},headers={'Origin':'https://untrusted.example'}).status_code==403
        assert c.get('/api/benchmarks').json()['agent'][0]['RuntimeSeconds']=='35.75'
        assert c.get('/api/benchmarks').json()['ml'] is None


def test_failed_job_and_recovery(setup,monkeypatch):
    project,_=setup
    def fail(*a,**k): raise RuntimeError('Controlled test failure')
    monkeypatch.setattr('backend.api.service.run',fail)
    with TestClient(create_app(project)) as c:
        key=c.post('/api/runs',json={'dataset_id':registered(c)}).json()['id']
        for _ in range(100):
            r=c.get('/api/runs/'+key).json()
            if r['status']=='failed': break
            time.sleep(.02)
        assert r['status']=='failed' and 'Controlled test failure' in r['error']
        assert c.get(f'/api/runs/{key}/images').status_code==409
        c.app.state.service.store.execute("UPDATE runs SET status='running' WHERE id=?",(key,))
    with TestClient(create_app(project)) as c:
        assert c.get('/api/runs/'+key).json()['stage']=='interrupted'


def test_rejected_submission_has_visible_terminal_state(setup,monkeypatch):
    project,_=setup
    with TestClient(create_app(project)) as c:
        key=registered(c)
        def unavailable(*_):
            raise RuntimeError('executor stopped')
        monkeypatch.setattr(c.app.state.service.executor,'submit',unavailable)
        assert c.post('/api/runs',json={'dataset_id':key}).status_code==429
        run,=c.get('/api/runs').json()
        assert run['status']=='failed' and run['progress']['stage']=='submission_failed'
