import numpy as np
import pytest
from pathlib import Path
from research.phase4 import transform, DEFECTS, BINARY, CORE, NEURAL, numeric, write_csv, read_csv, train, score_report


def fixture():
    image=np.full((96,96,3),110,np.uint8); mask=np.zeros((96,96),bool); mask[32:64,32:64]=True
    image[mask]=200
    return image,mask


def test_transforms_reproducible():
    image,mask=fixture()
    for kind in DEFECTS:
        a,ma,pa=transform(image,mask,kind,np.random.default_rng(8))
        b,mb,pb=transform(image,mask,kind,np.random.default_rng(8))
        assert np.array_equal(a,b) and np.array_equal(ma,mb) and pa==pb
        assert a.shape==image.shape and ma.shape==mask.shape
    assert image[40,40,0]==200


def test_removed_empty_mask():
    image,mask=fixture()
    for kind in ('removed','dark_hole'):
        a,m,p=transform(image,mask,kind,np.random.default_rng(8))
        assert not m.any() and not np.array_equal(a,image)
        assert BINARY[kind]=='MISSING'


def test_displacement_and_resize():
    image,mask=fixture()
    _,m,p=transform(image,mask,'displaced',np.random.default_rng(8))
    assert not np.array_equal(m,mask) and m.sum()>0 and p['dx']!=0
    _,m,p=transform(image,mask,'resized',np.random.default_rng(8))
    assert 0<m.sum()<mask.sum()


def test_occlusion_is_not_absence():
    image,mask=fixture()
    _,m,_=transform(image,mask,'occluded',np.random.default_rng(8))
    assert 0<m.sum()<mask.sum()
    assert 'occluded' not in BINARY and 'displaced' not in BINARY


def test_invalid_transform():
    image,mask=fixture()
    with pytest.raises(ValueError): transform(image,mask,'unknown',np.random.default_rng(1))


def test_numeric_missing_is_nan():
    x=numeric([{'edge_support':'0.5','interior_range':''}],['edge_support','interior_range'])
    assert x[0,0]==.5 and np.isnan(x[0,1])


def test_grouped_training_and_shadow_scores(tmp_path):
    rows=[]
    for group in ('A','B'):
        for i in range(8):
            missing=i%2==0
            rows.append(dict(sample_id=f'{group}{i}',assembly=group,source_image='test',source_id=group,stencil_id=i,defect='removed' if missing else 'normal',label='MISSING' if missing else 'PRESENT',source_approval='MANUAL',baseline_prediction='UNCERTAIN' if missing else 'PRESENT',quality_issue='',**{k:float(i%2)+.01*i for k in CORE},**{k:'' for k in NEURAL}))
    rows.append({**rows[0], 'sample_id': 'held_out_stress_only', 'defect': 'rimmed_hole'})
    path=tmp_path/'features.csv'; write_csv(path,rows); out=tmp_path/'ml'; train(path,out)
    metrics=read_csv(out/'metrics.csv'); fitted=[r for r in metrics if r['model']!='classical_selective']
    assert len(fitted)==6 and all(int(r['train_count'])==8 and int(r['test_count'])==8 for r in fitted)
    import joblib
    bundle=joblib.load(out/'logistic.joblib'); assert set(bundle['features'])==set(CORE)
    report=tmp_path/'report.csv'; write_csv(report,[dict(stencil_id=1,name='bolt',presence='UNCERTAIN',visibility='VISIBLE',evidence_category='bolt',evidence_quality_issue='',**{'evidence_'+k:1.0 for k in CORE})])
    score_report(report,out/'logistic.joblib',tmp_path/'shadow.csv'); result=read_csv(tmp_path/'shadow.csv')[0]
    assert result['existing_presence']=='UNCERTAIN' and result['experimental_prediction'] in ('PRESENT','MISSING')
    assert read_csv(report)[0]['presence']=='UNCERTAIN'


def test_single_assembly_rejected(tmp_path):
    path=tmp_path/'features.csv'; write_csv(path,[dict(sample_id='a',assembly='one',label='PRESENT',quality_issue='',**{k:1 for k in CORE})])
    with pytest.raises(ValueError,match='two distinct assembly'): train(path,tmp_path/'ml')
