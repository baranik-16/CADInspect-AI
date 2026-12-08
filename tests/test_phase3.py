from backend.inspection.fusion.hybrid import fuse,box_iou,assign_candidates
from backend.inspection.fusion.evidence import Evidence,InspectionResult

def item(i,p='PRESENT',score=.5,box=None,issue=None):
    box=box or (i*100,0,50,50)
    e=Evidence(i,'bolt','bolts_m8',1.,box,1.,.5,40.,20.,5.,20.,quality_issue=issue)
    r=InspectionResult(i,str(i),'VISIBLE',p,'NOT_ASSESSED','NOT_MEASURED','NOT_MEASURED',p,'baseline',e)
    return r,{'vision':{'state':'COMPUTED','aligned_cosine':score,'sam':{'candidate_bbox_xywh':box,'valid_fraction':1.,'expected_iou':.9,'predicted_mask_quality':1.02}}}

def go(*items):
    rs,rows=map(list,zip(*items)); final,graph=fuse(rs,rows); return final,rows,graph

def test_high_overlap_does_not_prove_presence():
    rs,rows,g=go(item(1,'MISSING',.3),item(2),item(3)); assert rs[0].presence=='MISSING'

def test_conflict_abstains():
    rs,rows,g=go(item(1,'MISSING',.7),item(2),item(3)); assert rs[0].presence=='UNCERTAIN'

def test_anomaly_preserves_presence():
    rs,rows,g=go(item(1,score=.2),item(2),item(3)); assert rs[0].status=='ANOMALOUS' and rs[0].presence=='PRESENT'

def test_quality_gate():
    rs,rows,g=go(item(1,'UNCERTAIN',issue='fragmented'),item(2),item(3)); assert rs[0].presence=='UNCERTAIN'

def test_promotion():
    rs,rows,g=go(item(1,'UNCERTAIN'),item(2),item(3)); assert rs[0].presence=='PRESENT'

def test_assignment_dedup():
    a,b=item(1,box=(0,0,50,50)),item(2,box=(0,0,50,50))
    assignment = assign_candidates([a[0], b[0]], [a[1], b[1]])
    assert len(assignment) == 1
    assert next(iter(assignment.values()))['state'] == 'AMBIGUOUS'


def test_same_candidate_for_two_expected_regions_cannot_promote_presence():
    from research.fusion_replay import local_proposals

    a = item(1, 'UNCERTAIN', box=(0, 0, 50, 50))
    b = item(2, 'UNCERTAIN', box=(30, 0, 50, 50))
    for _, row in (a, b):
        row['vision']['sam']['candidate_bbox_xywh'] = (15, 0, 50, 50)
    results, rows, _ = go(a, b, item(3), item(4))
    assert [result.presence for result in results[:2]] == ['UNCERTAIN', 'UNCERTAIN']
    assert {row['fusion']['assignment']['state'] for row in rows[:2] if row['fusion']['assignment']} == {'AMBIGUOUS'}
    originals, evidence = map(list, zip(a, b, item(3), item(4)))
    without_assignment, _ = fuse(originals, evidence, candidate_assigner=local_proposals)
    assert [result.presence for result in without_assignment[:2]] == ['PRESENT', 'PRESENT']

def test_no_vision():
    r,_=item(1); rs,rows,g=go((r,{})); assert rs[0]==r

def test_graph():
    rs,rows,g=go(item(1),item(2)); assert len(g['nodes'])==2 and 'same_family' in g['edges'][0]['relations']

def test_pipeline_fusion(tmp_path):
    import json
    import numpy as np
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
    out=tmp_path/'results'; summary=run(d,out,vision=FakeVision(),fusion=True)
    assert summary[0]['fusion']['actions']=={'RETAIN':1}
    folder=out/'assembly_01/BG_00'
    assert (folder/'assembly_graph.json').exists()
    row=json.loads((folder/'inspection.json').read_text())['components'][0]
    assert row['fusion']['baseline_presence']=='PRESENT' and row['status']=='PRESENT'
