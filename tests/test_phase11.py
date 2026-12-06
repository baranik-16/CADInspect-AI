import csv
import json
import pytest
from research.phase11 import metrics, evaluate, digest, write_csv


def test_abstentions_count_against_recall():
    m=metrics([('MISSING','MISSING'),('MISSING','UNCERTAIN'),('PRESENT','MISSING'),('PRESENT','PRESENT')])
    assert m['coverage']==.75 and m['missing_recall']==.5 and m['missing_f1']==.5


def test_zero_denominators():
    m=metrics([('PRESENT','UNCERTAIN')]); assert m['missing_recall'] is None and m['decisive_accuracy'] is None


def test_review_contract(tmp_path):
    source=tmp_path/'source.zip'; source.write_bytes(b'dataset'); sha=digest(source)
    row=dict(dataset_sha256=sha,assembly_id='a',image='x.png',stencil_id=1,label='PENDING',reviewer='',note='')
    labels=tmp_path/'labels.csv'; write_csv(labels,[row]); (tmp_path/'manifest.json').write_text(json.dumps(dict(dataset_sha256=sha,keys=[['a','x.png',1]])))
    folder=tmp_path/'reports'; folder.mkdir(); out=tmp_path/'eval'
    with pytest.raises(ValueError,match='No independently'): evaluate(source,labels,[folder],out)
    row.update(label='MISSING',reviewer='reviewer',note='empty location'); write_csv(labels,[row])
    with pytest.raises(ValueError,match='Report key'): evaluate(source,labels,[folder],out)
    (folder/'inspection.json').write_text(json.dumps(dict(assembly_id='a',image='x.png',components=[dict(stencil_id=1,presence='UNCERTAIN')])))
    evaluate(source,labels,[folder],out)
    with (out/'metrics.csv').open(encoding='utf-8-sig') as f: result=next(csv.DictReader(f))
    assert result['missing_recall']=='0.0' and result['abstentions']=='1'
    source.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Dataset or review'): evaluate(source,labels,[folder],out)
