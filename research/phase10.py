"""Offline cost-sensitive Q-learning over recorded synthetic inspection evidence.

No production decision overrides. Costs are experimental reward units, not seconds.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import precision_recall_fscore_support

from research.phase4 import CORE, NEURAL, numeric, write_csv

ACTIONS = ('PRESENT', 'MISSING', 'REVIEW', 'ACQUIRE')
REWARD = {'correct': 1., 'false_missing': -1., 'false_present': -3., 'review': -.25}


def configuration(kind):
    if kind == 'classical':
        return [list(CORE[:1])+list(CORE[-2:]), list(CORE)], [.10], ['texture_contrast']
    return [list(CORE), list(CORE)+list(NEURAL[:2]), list(CORE)+list(NEURAL)], [.10,.18], ['dino','sam']


def fit_scores(train, test, fields):
    y=np.array([int(r['label']=='MISSING') for r in train])
    if len(set(y)) != 2: raise ValueError('Training partition requires both labels')
    result=[]
    for f in fields:
        model=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True), StandardScaler(), LogisticRegression(class_weight='balanced',max_iter=1000,random_state=42))
        model.fit(numeric(train,f),y)
        result.append(model.predict_proba(numeric(test,f))[:,1])
    return np.column_stack(result)


def state(stage, scores):
    # Coarse discretisation reduces sample requirements; no labels or IDs in state.
    return stage, min(4,int(scores[stage]*5))


def terminal_reward(action, label):
    if action=='REVIEW': return REWARD['review']
    if action==label: return REWARD['correct']
    return REWARD['false_present' if label=='MISSING' else 'false_missing']


def allowed(stage, costs):
    return ACTIONS if stage<len(costs) else ACTIONS[:3]


def learn(scores, labels, costs, seed=42, episodes=6000):
    rng=np.random.default_rng(seed)
    q=defaultdict(lambda:np.zeros(4))
    visits=Counter()
    for ep in range(episodes):
        i=int(rng.integers(len(labels))); stage=0
        eps=max(.05, .5*(1-ep/episodes))
        while True:
            s=state(stage,scores[i]); acts=allowed(stage,costs)
            a=int(rng.integers(len(acts))) if rng.random()<eps else int(np.argmax(q[s][:len(acts)]))
            action=acts[a]; visits[(s,a)]+=1
            if action=='ACQUIRE':
                target=-costs[stage]+max(q[state(stage+1,scores[i])][:len(allowed(stage+1,costs))])
            else: target=terminal_reward(action,labels[i])
            alpha=1/visits[(s,a)]**.6
            q[s][a]+=alpha*(target-q[s][a])
            if action!='ACQUIRE': break
            stage+=1
    return q,visits


def rollout(scores, costs, policy, q=None, visits=None):
    stage=0; total=0.; actions=[]
    while True:
        p=scores[stage]; acts=allowed(stage,costs); s=state(stage,scores)
        if policy=='cheap': action='MISSING' if p>=.5 else 'PRESENT'
        elif policy=='exhaustive': action='ACQUIRE' if stage<len(costs) else ('MISSING' if p>=.5 else 'PRESENT')
        elif policy=='heuristic': action=('MISSING' if p>=.8 else 'PRESENT' if p<=.2 else 'ACQUIRE' if stage<len(costs) else 'REVIEW')
        elif policy=='q_learning':
            seen=[a for a in range(len(acts)) if visits.get((s,a),0)]
            action=acts[max(seen,key=lambda a:q[s][a])] if seen else 'REVIEW'
        else: raise ValueError('Unknown policy')
        actions.append(action)
        if action!='ACQUIRE': return action,stage,total,actions
        total+=costs[stage]; stage+=1


def evaluate(path, out, kind='hybrid', seed=42, episodes=6000):
    fields,costs,tools=configuration(kind)
    with path.open(encoding='utf-8-sig',newline='') as f: all_rows=list(csv.DictReader(f))
    rows=[r for r in all_rows if r['label'] in ('PRESENT','MISSING') and not r['quality_issue']]
    if not rows or any(not r.get(k) for r in rows for k in fields[-1]):
        raise ValueError('Required evidence missing: use complete hybrid features.csv for hybrid, or classical features.csv for classical')
    if not np.isfinite(numeric(rows,fields[-1])).all(): raise ValueError('Non-finite evidence')
    if len({r['sample_id'] for r in rows})!=len(rows): raise ValueError('Duplicate sample IDs')
    groups=np.array([r['assembly'] for r in rows]); y=np.array([r['label'] for r in rows]);
    if len(set(groups))<2: raise ValueError('At least two independent assembly groups required')
    if any(len({r['assembly'] for r in rows if r['source_id']==sid})!=1 for sid in {r['source_id'] for r in rows}): raise ValueError('Source spans assembly groups')
    out.mkdir(parents=True,exist_ok=True); metrics=[]; predictions=[]; policies=[]
    for tr,te in LeaveOneGroupOut().split(rows,y,groups):
        train=[rows[i] for i in tr]; test=[rows[i] for i in te]; held=str(groups[te[0]])
        # Source-held-out scores for policy training, avoiding in-sample classifier scores.
        source=np.array([r['source_id'] for r in train]); train_scores=np.empty((len(train),len(fields)))
        if len(set(source))<2: raise ValueError('At least two training source groups required per fold')
        for a,b in LeaveOneGroupOut().split(train,groups=source):
            train_scores[b]=fit_scores([train[i] for i in a],[train[i] for i in b],fields)
        q,visits=learn(train_scores,y[tr],costs,seed,episodes)
        test_scores=fit_scores(train,test,fields)
        policies.append({'held_out':held,'states':[{'stage':s[0],'score_bin':s[1],'q':v.tolist(),'visits':[visits[(s,a)] for a in range(4)]} for s,v in sorted(q.items())]})
        for policy in ('cheap','exhaustive','heuristic','q_learning'):
            fold=[]
            for r,s in zip(test,test_scores):
                p,stage,cost,actions=rollout(s,costs,policy,q,visits)
                fold.append(dict(policy=policy,held_out=held,sample_id=r['sample_id'],actual=r['label'],predicted=p,acquisitions=stage,cost=cost,reward=terminal_reward(p,r['label'])-cost,actions=';'.join(actions)))
            predictions.extend(fold); n=len(fold); decided=[r for r in fold if r['predicted']!='REVIEW']; true=[int(r['actual']=='MISSING') for r in fold]; pred=[int(r['predicted']=='MISSING') for r in fold]
            # Review counts as not detected for missing recall; report escaped misses separately.
            precision,recall,f1,_=precision_recall_fscore_support(true,pred,average='binary',zero_division=0)
            metrics.append(dict(policy=policy,held_out=held,samples=n,coverage=len(decided)/n,decisive_accuracy=sum(r['actual']==r['predicted'] for r in decided)/len(decided) if decided else None,missing_precision=float(precision),missing_recall=float(recall),missing_f1=float(f1),false_present=sum(r['actual']=='MISSING' and r['predicted']=='PRESENT' for r in fold),false_missing=sum(r['actual']=='PRESENT' and r['predicted']=='MISSING' for r in fold),reviews=n-len(decided),mean_acquisitions=float(np.mean([r['acquisitions'] for r in fold])),mean_cost=float(np.mean([r['cost'] for r in fold])),mean_reward=float(np.mean([r['reward'] for r in fold]))))
    write_csv(out/'metrics.csv',metrics);write_csv(out/'predictions.csv',predictions)
    (out/'policy.json').write_text(json.dumps({'experimental':True,'synthetic_only':True,'feature_mode':kind,'stage_fields':fields,'tools':tools,'costs':costs,'reward':REWARD,'seed':seed,'episodes':episodes,'source_approval_counts':dict(Counter(r['source_approval'] for r in rows)),'policies':policies},indent=2),encoding='utf-8')
    for m in metrics: print(m['policy'],m['held_out'],f"F1={m['missing_f1']:.3f} coverage={m['coverage']:.3f} reward={m['mean_reward']:.3f} calls={m['mean_acquisitions']:.3f}")
    return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('features',type=Path); p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=['classical','hybrid'],default='hybrid');p.add_argument('--seed',type=int,default=42);p.add_argument('--episodes',type=int,default=6000);a=p.parse_args()
    if a.episodes<1: p.error('episodes must be positive')
    evaluate(a.features,a.out,a.mode,a.seed,a.episodes)

if __name__=='__main__': main()
