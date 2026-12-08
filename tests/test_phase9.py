from backend.copilot.service import Question, DocumentIndex, answer
from backend.api.store import Store, now, encode
from backend.api.main import create_app
from fastapi.testclient import TestClient
import pytest

RUN='a'*32
DATA='b'*64
@pytest.fixture
def catalog(tmp_path):
    docs=tmp_path/'docs'; docs.mkdir(); (docs/'geometry.md').write_text('# Calibration\nMillimetre measurements require calibrated cameras and physical scale. No certified metrology.')
    db=Store(tmp_path/'test.sqlite')
    db.execute('INSERT INTO datasets VALUES (?,?,?,?)',(DATA,'test.zip','[]',now()))
    db.execute('INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?)',(RUN,DATA,'classical','running','inspection',now(),now(),'{}',None,None))
    components=[dict(stencil_id=1,name='Bolt',presence='MISSING',status='MISSING',reason='Empty hole'),dict(stencil_id=2,name='Nut',presence='NOT_ASSESSABLE',status='NOT_VISIBLE',reason='Hidden'),dict(stencil_id=3,name='Washer',presence='PRESENT',status='PRESENT',reason='Edges')]
    db.complete(RUN,[{'image_id':'0001','assembly_id':'Case','image':'a.png','counts':{'MISSING':1,'NOT_VISIBLE':1,'PRESENT':1}}],[('0001',{'assembly_id':'Case','components':components},[{'stencil_id':3,'name':'Washer','geometry_state':'PROVISIONAL','displacement_px':3.2,'equivalent_diameter_ratio':1.1}],None,None)])
    return db,tmp_path,DocumentIndex(docs)

def ask(catalog,question,**kw):
    return answer(*catalog,Question(question=question,run_id=RUN,image_id='0001',**kw))

def test_missing_excludes_hidden(catalog):
    r=ask(catalog,'Which components are missing?'); assert '#1 Bolt' in r['answer'] and '#2' not in r['answer']

def test_geometry(catalog):
    r=ask(catalog,'Largest positional deviation'); assert '3.20 px' in r['answer']

def test_component(catalog):
    assert 'Empty hole' in ask(catalog,'Why component 1?')['answer']

def test_scope_conflict(catalog):
    assert any('conflicts' in w for w in ask(catalog,'Why component 1?',component_id=3)['warnings'])

def test_not_present_uses_missing_predictions(catalog):
    assert ask(catalog,'How many components are not present?')['answer'] == ask(catalog,'How many components are missing?')['answer']

def test_docs(catalog):
    r=ask(catalog,'What equipment for millimetre measurements?'); assert r['route']=='documents' and 'calibrated cameras' in r['answer']

def test_local_fallback(catalog,monkeypatch):
    monkeypatch.delenv('CADINSPECT_OLLAMA_MODEL',raising=False)
    r=ask(catalog,'What equipment for millimetre measurements?',mode='local'); assert r['mode']=='offline' and r['sources']

def test_unknown_run(catalog):
    with pytest.raises(LookupError): answer(*catalog,Question(question='missing components',run_id='c'*32,image_id='0001'))

def test_api(tmp_path):
    with TestClient(create_app(tmp_path,tmp_path/'storage')) as c:
        assert c.get('/api/copilot/status').json()['read_only']
        assert c.post('/api/copilot/ask',json={'question':'unknown'}).status_code==200
        assert c.post('/api/copilot/ask',json={'question':'unknown','sql':'DROP TABLE runs'}).status_code==422


def test_local_selection(catalog,monkeypatch):
    from backend.copilot import service
    monkeypatch.setattr(service,'local_select',lambda q,h:h[:1])
    r=ask(catalog,'What equipment for millimetre measurements?',mode='local')
    assert r['mode']=='local_extract' and len(r['sources'])==1

def test_compare(catalog):
    r=ask(catalog,'Compare runs',compare_run_id=RUN)
    assert len(r['sources'])==2 and 'MISSING' in r['answer']


def test_empty_local_selection_keeps_evidence(catalog,monkeypatch):
    from backend.copilot import service
    monkeypatch.setattr(service,'local_select',lambda q,h:[])
    r=ask(catalog,'What equipment for millimetre measurements?',mode='local')
    assert r['mode']=='offline' and r['sources'] and 'calibrated cameras' in r['answer']

def test_diagram_excluded(tmp_path):
    (tmp_path/'a.md').write_text('# Metrology\n```mermaid\nA --> B[Calibrated cameras and dimensional metrology]\n```\nCalibrated cameras provide traceable physical scale for dimensional metrology.')
    hits=DocumentIndex(tmp_path).search('calibrated dimensional metrology')
    assert hits and all('-->' not in h['text'] for h in hits)


def test_stale_comparison_does_not_override_missing_query(catalog):
    r=ask(catalog,'Which components are missing?',compare_run_id=RUN)
    assert '#1 Bolt' in r['answer'] and len(r['sources'])==1
    assert any('Comparison selection ignored' in w for w in r['warnings'])


def test_follow_up_keeps_explicit_inspection_scope(catalog):
    first=ask(catalog,'Explain component 1')
    followed=answer(*catalog,Question(question='Why is it missing?',context=first['context']))
    assert 'Empty hole' in followed['answer'] and followed['context']['component_id']==1
    with pytest.raises(LookupError):
        answer(*catalog,Question(question='Why is it missing?',run_id='c'*32,image_id='0001',context=first['context']))


def test_compound_status_counts(catalog):
    r=ask(catalog,'How many are missing and not_visible?')
    assert 'MISSING 1' in r['answer'] and 'NOT_ASSESSABLE 1' in r['answer']


def test_verified_model_sentences_and_cloud_guard(catalog,monkeypatch):
    from backend.copilot import service
    import json
    calls=[]
    def response(path, body=None, **_):
        calls.append(path)
        if path=='/api/tags':
            return {'models':[{'name':'demo:latest','size':42}]}
        return {'message':{'content':json.dumps({'selections':[{'id':1,'sentence':1}]})}}
    monkeypatch.setenv('CADINSPECT_OLLAMA_MODEL','demo')
    monkeypatch.setattr(service,'ollama_json',response)
    r=ask(catalog,'What equipment for millimetre measurements?',mode='local')
    assert r['mode']=='local_extract' and r['answer'].endswith('physical scale. [1]')
    monkeypatch.setenv('CADINSPECT_OLLAMA_MODEL','demo:cloud')
    calls.clear()
    assert ask(catalog,'What equipment for millimetre measurements?',mode='local')['mode']=='offline'
    assert calls==[]
