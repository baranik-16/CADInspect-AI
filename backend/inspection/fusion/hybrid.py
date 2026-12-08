"""Conservative, auditable fusion of structural and neural evidence."""
from dataclasses import replace
from statistics import median
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
import networkx as nx


def box_iou(a, b):
    x,y,w,h=a; X,Y,W,H=b
    intersection=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    union=w*h+W*H-intersection
    return intersection/union if union else 0.


def assembly_graph(results):
    graph=nx.Graph()
    for r in results:
        graph.add_node(r.stencil_id, name=r.name, family=r.evidence.peer_group, visibility=r.visibility)
    for i,r in enumerate(results):
        a=r.evidence
        if a.quality_issue or not a.bbox_xywh: continue
        for s in results[i+1:]:
            b=s.evidence
            if b.quality_issue or not b.bbox_xywh: continue
            x,y,w,h=a.bbox_xywh; X,Y,W,H=b.bbox_xywh
            d=math.hypot(x+w/2-X-W/2,y+h/2-Y-H/2)
            relations=[]
            if a.peer_group==b.peer_group: relations.append('same_family')
            if d<=2*max(min(w,h),min(W,H)): relations.append('nearby')
            if relations: graph.add_edge(r.stencil_id,s.stencil_id,relations=relations,distance_px=d)
    return graph


def assign_candidates(results, rows):
    """Assign localized proposals one-to-one and expose competing explanations."""
    groups={}
    for r,row in zip(results,rows):
        v=row.get('vision',{}); sam=v.get('sam') or {}
        if r.evidence.quality_issue or not r.evidence.bbox_xywh or v.get('state')!='COMPUTED': continue
        box=sam.get('candidate_bbox_xywh')
        if not box or min(box[2:]) <= 0 or sam.get('valid_fraction',0)<.95: continue
        groups.setdefault(r.evidence.peer_group,[]).append((r,box,sam))
    assigned={}
    for group in groups.values():
        # Merge highly overlapping proposals of the same family. Keep highest quality representative.
        candidates=[]
        for r,box,sam in sorted(group,key=lambda p:p[2].get('predicted_mask_quality',0),reverse=True):
            if not any(box_iou(box,b)>.8 for _,b,_ in candidates): candidates.append((r.stencil_id,box,sam))
        targets=[r for r in results if r.evidence.peer_group==group[0][0].evidence.peer_group and r.evidence.bbox_xywh and not r.evidence.quality_issue]
        n=len(targets); m=len(candidates)
        unmatched = .8
        cost=np.full((n,m+n),unmatched)
        for i,r in enumerate(targets):
            x,y,w,h=r.evidence.bbox_xywh
            for j,(_,box,sam) in enumerate(candidates):
                X,Y,W,H=box
                distance=math.hypot((x+w/2-X-W/2)/w, (y+h/2-Y-H/2)/h)
                overlap=box_iou(r.evidence.bbox_xywh,box)
                if overlap >= .20 and distance <= .55:
                    cost[i,j]=.6*(1-overlap)+.3*distance+.1*(1-np.clip(sam.get('predicted_mask_quality',0),0,1))
        ii,jj=linear_sum_assignment(cost)
        for i,j in zip(ii,jj):
            if j<m and cost[i,j]<unmatched:
                source,box,sam=candidates[j]
                competing_target = np.delete(cost[:, j], i).min(initial=unmatched)
                competing_candidate = np.delete(cost[i], j).min()
                margin = float(min(competing_candidate, competing_target) - cost[i,j])
                assigned[targets[i].stencil_id] = {
                    'source_stencil': source, 'bbox_xywh': box, 'cost': float(cost[i,j]),
                    'state': 'MATCHED' if margin >= .08 else 'AMBIGUOUS',
                    'cost_margin': margin, 'identity_verified': False,
                }
    return assigned


def fuse(results, rows, *, candidate_assigner=assign_candidates):
    """Fuse evidence with guarded association by default. Offline replays may ablate it."""
    graph=assembly_graph(results); assignment=candidate_assigner(results,rows)
    by_id={r.stencil_id:(r,row) for r,row in zip(results,rows)}
    final=[]
    for r,row in zip(results,rows):
        v=row.get('vision',{}); sam=v.get('sam') or {}; e=r.evidence
        match = assignment.get(r.stencil_id)
        f={'baseline_presence':r.presence,'baseline_status':r.status,'action':'RETAIN','peer_count':0,'peer_similarity_ratio':None,'assignment':match,'reason':'No additional reliable decision evidence'}
        if match and match['state'] == 'AMBIGUOUS':
            f['reason'] = 'Competing candidate correspondence; proposal cannot support a promotion'
        score=v.get('aligned_cosine'); peers=[]
        if v.get('state')=='COMPUTED' and score is not None and not e.quality_issue and e.bbox_xywh:
            for other in graph.neighbors(r.stencil_id):
                p,pr=by_id[other]; pv=pr.get('vision',{}); ps=pv.get('aligned_cosine')
                if p.presence=='PRESENT' and p.anomaly!='DETECTED' and p.evidence.peer_group==e.peer_group and pv.get('state')=='COMPUTED' and ps is not None and ps>0 and .5<=min(p.evidence.bbox_xywh[2:])/min(e.bbox_xywh[2:])<=2:
                    peers.append(ps)
            f['peer_count']=len(peers)
            if len(peers)>=2: f['peer_similarity_ratio']=float(score/median(peers))
            ratio=f['peer_similarity_ratio']
            # Neural evidence never proves absence or overrides a missing prediction by overlap alone.
            if r.presence=='MISSING':
                f['reason']='Structural absence evidence retained; segmentation overlap cannot establish identity'
                if ratio is not None and ratio>=1.10:
                    r=replace(r,presence='UNCERTAIN',status='UNCERTAIN',reason=r.reason+'; conflicting peer-relative neural evidence')
                    f.update(action='REVIEW_CONFLICT',reason='Neural similarity unusually high relative to present peers')
            elif r.presence=='PRESENT' and ratio is not None and ratio<.65:
                r=replace(r,anomaly='DETECTED',status='ANOMALOUS',reason=r.reason+'; low peer-relative neural similarity (review)')
                f.update(action='FLAG_ANOMALY',reason='Low peer-relative similarity; presence evidence retained')
            elif (r.presence=='UNCERTAIN' and not e.head_conflict and ratio is not None and ratio>=.90
                  and e.edge_support is not None and e.edge_support>=.42 and e.interior_range>=28
                  and e.highlight_contrast>=10 and sam.get('expected_iou',0)>=.65
                  and sam.get('valid_fraction',0)>=.95 and match and match['state']=='MATCHED'
                  and match['source_stencil']==r.stencil_id):
                r=replace(r,presence='PRESENT',status='ANOMALOUS' if r.anomaly=='DETECTED' else 'PRESENT',reason='Provisional hybrid presence: structural, peer-relative neural and assigned geometry evidence agree')
                f.update(action='PROMOTE_PRESENT',reason='Multiple complementary evidence gates satisfied')
        row.update(presence=r.presence,status=r.status,anomaly=r.anomaly,reason=r.reason)
        row['fusion']=f; final.append(r)
    return final, nx.node_link_data(graph,edges='edges')
