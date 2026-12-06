import csv
import numpy as np
import pytest
from research.phase10 import (ACTIONS, configuration, state, terminal_reward, learn,
                             rollout, evaluate, fit_scores)
from research.phase4 import CORE, NEURAL


def test_reward_asymmetry():
    assert terminal_reward('PRESENT','MISSING') < terminal_reward('MISSING','PRESENT') < terminal_reward('REVIEW','MISSING') < terminal_reward('PRESENT','PRESENT')


def test_budget_and_cost():
    pred,stage,cost,actions=rollout([.5,.5,.9],[.1,.18],'exhaustive')
    assert pred=='MISSING' and stage==2 and cost==pytest.approx(.28) and actions==['ACQUIRE','ACQUIRE','MISSING']


def test_q_learns_useful_acquisition():
    scores=np.array([[.5,.05],[.5,.95]])
    q,v=learn(scores,['PRESENT','MISSING'],[.1],episodes=4000)
    assert rollout(scores[0],[.1],'q_learning',q,v)[:2]==('PRESENT',1)
    assert rollout(scores[1],[.1],'q_learning',q,v)[:2]==('MISSING',1)


def test_unseen_state_reviews():
    q,v=learn(np.array([[.05],[.95]]),['PRESENT','MISSING'],[],episodes=100)
    assert rollout([.5],[],'q_learning',q,v)[0]=='REVIEW'


def test_determinism():
    x=np.array([[.5,.05],[.5,.95]])
    q,v=learn(x,['PRESENT','MISSING'],[.1],seed=12,episodes=100)
    q2,v2=learn(x,['PRESENT','MISSING'],[.1],seed=12,episodes=100)
    assert v==v2 and all(np.array_equal(q[k],q2[k]) for k in q)


def fixture_csv(path):
    rows=[]
    for a in range(2):
        for s in range(2):
            for label in ('PRESENT','MISSING'):
                rows.append(dict(sample_id=f'{a}-{s}-{label}',assembly=str(a),source_id=f'{a}-{s}',label=label,quality_issue='',source_approval='PROVISIONAL',**{k:float(label=='MISSING')+.01*s for k in CORE+NEURAL}))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return rows


def test_grouped_evaluation(tmp_path):
    p=tmp_path/'features.csv';fixture_csv(p)
    result=evaluate(p,tmp_path/'out',episodes=200)
    assert len(result)==8 and all(r['samples']==4 for r in result)
    assert all(0<=r['mean_acquisitions']<=2 for r in result)
    assert (tmp_path/'out/policy.json').is_file()


def test_missing_neural_rejected(tmp_path):
    p=tmp_path/'features.csv'; rows=fixture_csv(p)
    for r in rows:r['sam_expected_iou']=''
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with pytest.raises(ValueError,match='Required evidence missing'):evaluate(p,tmp_path/'out')
