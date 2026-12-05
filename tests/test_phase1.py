from dataclasses import replace
import numpy as np
import cv2
from backend.inspection.components.extractor import ComponentGeometry
from backend.inspection.fusion.evidence import Evidence,peer_group
from backend.inspection.fusion.decision_engine import decide
from backend.inspection.registration.alignment import Alignment,register,project_ids,align_reference
from backend.inspection.detectors.classical_cv import inspect_component


def component(sid=1,visibility='VISIBLE'):
    return ComponentGeometry(sid,'Bolts_M8_'+str(sid),0,1600,.01,(40,40,40,40),(60.,60.),160.,.8,1.,None,1,visibility)


def evidence(sid=1,**kwargs):
    e=Evidence(sid,'bolt','bolts_m8',1.,(40,40,40,40),1.,.85,60.,25.,6.,50.)
    return replace(e,**kwargs)


OK=Alignment(0,0,.9,2.,True,'identity','test')


def test_present_and_anomaly_are_separate():
    e=evidence(reference_mae=25.,reference_changed_fraction=.5)
    r=decide(component(),e,[e],OK)
    assert r.presence=='PRESENT' and r.status=='ANOMALOUS' and r.anomaly=='DETECTED'


def test_empty_hole_requires_peer_evidence():
    e=evidence(edge_support=.45,interior_range=20.,median_contrast=-9.,highlight_contrast=5.)
    assert decide(component(),e,[e],OK).presence=='UNCERTAIN'
    assert decide(component(),e,[e,evidence(2),evidence(3)],OK).presence=='MISSING'


def test_flat_missing_requires_peers():
    e=evidence(edge_support=.02,interior_range=1.,median_contrast=0.,highlight_contrast=0.)
    assert decide(component(),e,[e,evidence(2),evidence(3)],OK).status=='MISSING'
    assert decide(component(),e,[e,evidence(2,peer_group='other'),evidence(3,peer_group='other')],OK).status=='UNCERTAIN'


def test_visibility_and_alignment_gates():
    e=evidence()
    assert decide(component(visibility='NOT_VISIBLE'),e,[e],OK).status=='NOT_VISIBLE'
    assert decide(component(),e,[e],replace(OK,accepted=False)).status=='UNCERTAIN'
    assert decide(component(),replace(e,quality_issue='fragmented'),[e],OK).status=='UNCERTAIN'


def test_peer_family_not_instance_id():
    assert peer_group('Bolts_M8_31')==peer_group('Bolts_M8_4')
    assert peer_group('Bolts_M10_4')!=peer_group('Bolts_M8_4')


def test_identity_and_blank_registration():
    ids=np.zeros((500,600),np.uint8); ids[120:400,150:450]=1
    im=np.zeros((*ids.shape,3),np.uint8); im[ids==1]=180
    valid=np.ones_like(ids,bool)
    a=register(ids,im,valid)
    assert a.accepted and a.method=='identity'
    assert not register(ids,np.zeros_like(im),valid).accepted


def test_translation_registration_and_projection():
    ids=np.zeros((600,800),np.uint8); ids[150:450,200:600]=7
    im=np.zeros((*ids.shape,3),np.uint8); im[ids==7]=180
    shifted=cv2.warpAffine(im,np.float32([[1,0,8],[0,1,-6]]),(800,600))
    a=register(ids,shifted,np.ones_like(ids,bool))
    assert a.accepted and a.method=='translation'
    assert abs(a.dx-8)<=2 and abs(a.dy+6)<=2
    projected=project_ids(ids,a)
    assert set(np.unique(projected))=={0,7}
    assert np.mean(projected==7)>.1


def test_fragmented_region_is_not_present():
    ids=np.zeros((120,120),np.uint8); ids[10:20,10:20]=1; ids[70:80,70:80]=1
    c=replace(component(),pixel_area=200,bbox_xywh=(10,10,70,70))
    e=inspect_component(ids,np.zeros((*ids.shape,3),np.uint8),np.ones_like(ids,bool),c)
    assert e.quality_issue and e.dominant_fraction==.5


def test_invalid_alpha_is_not_absence():
    ids=np.zeros((120,120),np.uint8); ids[40:80,40:80]=1
    valid=np.ones_like(ids,bool); valid[40:80,40:80]=False
    e=inspect_component(ids,np.zeros((*ids.shape,3),np.uint8),valid,component())
    assert e.quality_issue=='Insufficient opaque pixels'


def test_reference_registration():
    rng=np.random.default_rng(4); im=rng.integers(0,255,(200,240,3),dtype=np.uint8)
    aligned,valid,info=align_reference(im,np.ones(im.shape[:2],bool),im,np.ones(im.shape[:2],bool))
    assert info['accepted'] and np.array_equal(aligned,im) and valid.all()


def test_phase1_end_to_end(tmp_path):
    import json
    from PIL import Image
    from backend.inspection.pipeline import run
    d=tmp_path/'assembly'; d.mkdir()
    ids=np.zeros((300,400),np.uint8); ids[60:240,80:320]=1
    im=np.zeros((300,400,3),np.uint8); im[ids==1]=180
    Image.fromarray(im).save(d/'FG_00.png'); Image.fromarray(im).save(d/'BG_00.png')
    mask=np.zeros_like(im); mask[...,0]=ids
    Image.fromarray(mask).save(d/'Mask_00_00.bmp')
    (d/'0000.json').write_text(json.dumps({'Mask_00_00.bmp':[{'NodeId':0,'Name':'Box','StencilValue':1},{'NodeId':0,'Name':'Hidden bolt','StencilValue':2}]}))
    out=tmp_path/'results'; summary=run(d,out)
    assert summary[0]['mode']=='cad_only' and summary[0]['overall']=='REVIEW'
    result=json.loads((out/'assembly_01/BG_00/inspection.json').read_text())
    assert [r['status'] for r in result['components']]==['PRESENT','NOT_VISIBLE']
    assert (out/'assembly_01/BG_00/real_inspection.png').is_file()
