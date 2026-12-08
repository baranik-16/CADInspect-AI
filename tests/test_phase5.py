import json
from dataclasses import asdict, replace
import numpy as np
import pytest
from backend.inspection.agents.supervisor import Supervisor
from backend.inspection.fusion.evidence import Evidence, InspectionResult


def component(i=1,p='PRESENT',issue=None,visibility='VISIBLE'):
    e=Evidence(i,'bolt','bolts',1.,(10,10,30,30),1.,.8,40.,20.,5.,20.,quality_issue=issue)
    return InspectionResult(i,'bolt',visibility,p,'NOT_ASSESSED','NOT_MEASURED','NOT_MEASURED',p,'baseline',e)


def run(tmp_path,rs,**kw):
    rows=[asdict(r) for r in rs]; im=np.full((60,60,3),180,np.uint8); ids=np.zeros((60,60),np.uint8); ids[10:40,10:40]=1
    v=np.ones((60,60),bool)
    final,g,report=Supervisor(**kw).inspect(rs,rows,im,im,ids,v,tmp_path)
    return final,rows,report


def test_no_unnecessary_calls(tmp_path):
    final,rows,report=run(tmp_path,[component()],runtime='python',model=lambda r:{'prediction':'PRESENT','score':.1})
    assert report['used']==0 and final[0].presence=='PRESENT'


def test_disagreement_review(tmp_path):
    final,rows,report=run(tmp_path,[component()],runtime='python',model=lambda r:{'prediction':'MISSING','score':.52})
    assert final[0].presence=='UNCERTAIN' and rows[0]['agent']['disagreement'] and report['review_ids']==[1]
    assert report['tool_counts']=={'multiscale':1}


def test_budget_zero(tmp_path):
    final,rows,report=run(tmp_path,[component(p='MISSING')],runtime='python',budget=0)
    assert report['used']==0 and report['stop_reason']=='budget_exhausted' and final[0].presence=='MISSING'


def test_quality_gate(tmp_path):
    final,rows,report=run(tmp_path,[component(p='UNCERTAIN',issue='fragmented')],runtime='python',model=lambda r:pytest.fail('ML called for invalid region'))
    assert report['used']==0 and final[0].presence=='UNCERTAIN'


def test_lazy_vision_failure(tmp_path):
    def fail(): raise RuntimeError('model unavailable')
    final,rows,report=run(tmp_path,[component(p='MISSING')],runtime='python',vision_factory=fail)
    assert report['trace'][-1]['outcome']=='ERROR' and final[0].presence=='MISSING'
    assert report['unavailable_tools']['dino']=='model unavailable'
    assert [t['phase'] for t in report['transitions']].count('verify')==report['used']


def test_transient_tool_execution_retries_once_with_a_real_budget_charge(tmp_path):
    class Dino:
        def __init__(self): self.attempts=0
        def inspect(self,*_):
            self.attempts+=1
            if self.attempts==1: raise RuntimeError('transient')
            return {'state':'COMPUTED','aligned_cosine':.5,'sam':None}

    _,_,report=run(tmp_path,[component(p='UNCERTAIN')],runtime='langgraph',vision_factory=Dino,budget=3)
    assert [(item['tool'],item['outcome'],item['remaining_budget']) for item in report['trace']]==[
        ('multiscale','COMPUTED',2),('dino','ERROR',1),('dino','COMPUTED',0)]
    assert report['stop_reason']=='queue_complete'


def test_dino_and_sam_budget(tmp_path):
    class Dino:
        def inspect(self,*args): return {'state':'COMPUTED','aligned_cosine':.5,'sam':None}
    class Sam:
        def candidates(self,img,box):
            m=np.zeros(img.shape[:2],bool); x,y,X,Y=box; m[y:Y,x:X]=True
            return [m],[1.01]
    final,rows,report=run(tmp_path,[component(p='UNCERTAIN')],runtime='python',vision_factory=Dino,sam_factory=Sam,budget=3)
    assert report['tool_counts']=={'multiscale':1,'dino':1,'sam':1}
    assert rows[0]['vision']['sam']['identity_verified'] is False and final[0].presence=='UNCERTAIN'
    json.dumps(report,allow_nan=False)


def test_langgraph_parity(tmp_path):
    pytest.importorskip('langgraph.graph')
    for mode in ('python','langgraph'):
        final,rows,report=run(tmp_path,[component()],runtime=mode,model=lambda r:{'prediction':'MISSING','score':.52})
        assert final[0].presence=='UNCERTAIN' and report['used']==1


def test_pipeline_agent(tmp_path):
    from PIL import Image
    from backend.inspection.pipeline import run as pipeline
    d=tmp_path/'assembly'; d.mkdir(); ids=np.zeros((300,400),np.uint8); ids[60:240,80:320]=1
    im=np.zeros((300,400,3),np.uint8); im[ids==1]=180
    Image.fromarray(im).save(d/'FG_00.png'); Image.fromarray(im).save(d/'BG_00.png')
    mask=np.zeros_like(im); mask[...,0]=ids; Image.fromarray(mask).save(d/'Mask_00_00.bmp')
    (d/'0000.json').write_text(json.dumps({'Mask_00_00.bmp':[{'NodeId':0,'Name':'Box','StencilValue':1}]}))
    out=tmp_path/'results'; summary=pipeline(d,out,agent=Supervisor(runtime='python'))
    assert summary[0]['agent']['used']==0
    assert (out/'assembly_01/BG_00/agent_trace.json').exists()
