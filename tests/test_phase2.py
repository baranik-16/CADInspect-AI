import numpy as np
import pytest
from backend.inspection.detectors.vision import compare_features, choose_candidate, mask_iou, make_region, VisionEngine
from backend.inspection.fusion.evidence import Evidence


def test_identical_features():
    a=np.ones((4,4,3),np.float32); mask=np.ones((32,32),bool)
    aligned,local,_,_=compare_features(a,a,mask,mask)
    assert aligned==pytest.approx(1) and local==pytest.approx(1)


def test_invalid_patches():
    a=np.ones((4,4,3),np.float32); mask=np.ones((32,32),bool)
    with pytest.raises(ValueError): compare_features(a,a,mask,~mask)


def test_candidate_selection():
    expected=np.zeros((20,20),bool); expected[5:15,5:15]=True
    masks=[np.ones_like(expected),expected]
    result=choose_candidate(masks,[.9,.8],expected,np.ones_like(expected))
    assert result[0]==1 and result[1]==1
    assert mask_iou(expected,~expected)==0


def test_invalid_sam_proposal_cannot_displace_a_usable_alternative():
    expected=np.zeros((30,30),bool); expected[8:24,9:24]=True
    valid=np.ones_like(expected); valid[:7,:]=False
    mostly_outside=expected|~valid
    lower_confidence=expected.copy(); lower_confidence[8,:]=False
    chosen=choose_candidate([mostly_outside,lower_confidence],[.99,.70],expected,valid)
    assert chosen[0]==1 and chosen[2]==1.
    assert choose_candidate([mostly_outside],[.99],expected,valid) is None
    assert choose_candidate([expected],[.99],np.zeros_like(expected),valid) is None


def test_crop_coordinates():
    img=np.zeros((50,50,3),np.uint8); ids=np.zeros((50,50),np.uint8); ids[15:25,20:30]=3
    e=Evidence(3,'bolt','bolt',1,(20,15,10,10))
    r=make_region(img,img,ids,np.ones_like(ids,bool),e)
    assert r.origin==(8,3) and r.box==(12,12,22,22) and r.expected.sum()==100


def test_fake_model_evidence(tmp_path):
    class FakeDino:
        def encode(self,image,cache=False): return np.ones((4,4,3),np.float32)
    class FakeSam:
        def candidates(self,image,box):
            m=np.zeros(image.shape[:2],bool); x,y,r,b=box; m[y:b,x:r]=True
            return [m],[.9]
    v=VisionEngine.__new__(VisionEngine); v.dino=FakeDino(); v.sam=FakeSam()
    img=np.zeros((50,50,3),np.uint8); ids=np.zeros((50,50),np.uint8); ids[15:25,20:30]=3
    e=Evidence(3,'bolt','bolt',1,(20,15,10,10))
    result=v.inspect(img,img,ids,np.ones_like(ids,bool),e,tmp_path)
    assert result['state']=='COMPUTED' and result['sam']['expected_iou']==1
    assert result['sam']['identity_verified'] is False
    assert (tmp_path/'candidate_mask.png').exists()


def test_quality_gate(tmp_path):
    v=VisionEngine.__new__(VisionEngine)
    e=Evidence(3,'bolt','bolt',0,None,quality_issue='not visible')
    assert v.inspect(None,None,None,None,e,tmp_path)['state']=='SKIPPED'


def test_pipeline_vision_integration(tmp_path):
    import json
    from PIL import Image
    from backend.inspection.pipeline import run
    d=tmp_path/'assembly'; d.mkdir()
    ids=np.zeros((300,400),np.uint8); ids[60:240,80:320]=1
    im=np.zeros((300,400,3),np.uint8); im[ids==1]=180
    Image.fromarray(im).save(d/'FG_00.png'); Image.fromarray(im).save(d/'BG_00.png')
    mask=np.zeros_like(im); mask[...,0]=ids
    Image.fromarray(mask).save(d/'Mask_00_00.bmp')
    (d/'0000.json').write_text(json.dumps({'Mask_00_00.bmp':[{'NodeId':0,'Name':'Box','StencilValue':1}]}))
    class FakeVision:
        def inspect(self,*args): return {'state':'COMPUTED','aligned_cosine':.8,'sam':None}
        def metadata(self): return {'policy':'evidence_only'}
    out=tmp_path/'results'; summary=run(d,out,vision=FakeVision())
    assert summary[0]['vision']['coverage']=={'COMPUTED':1}
    row=json.loads((out/'assembly_01/BG_00/inspection.json').read_text())['components'][0]
    assert row['status']=='PRESENT' and row['vision']['aligned_cosine']==.8
