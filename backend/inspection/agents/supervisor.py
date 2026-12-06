"""Budgeted inspection supervisor. ML remains advisory; geometry is not identity."""
from collections import Counter
from dataclasses import asdict, replace
from typing import TypedDict, Any
from pathlib import Path
import math
import time
import cv2
import numpy as np
from backend.inspection.fusion.hybrid import assembly_graph, fuse

class State(TypedDict, total=False):
    rows: list
    trace: list
    queue: list
    used: int
    final: list
    graph: dict

CORE = ('edge_support','interior_range','interior_std','median_contrast','highlight_contrast','dominant_fraction','valid_fraction')

class ShadowModel:
    def __init__(self, path):
        import joblib
        self.bundle = joblib.load(path)  # trusted locally trained artifact only
        if tuple(self.bundle['features']) != CORE:
            raise ValueError('Agent requires the Phase 4 classical-feature model')
    def __call__(self, r):
        e = r.evidence
        values = [getattr(e,k) for k in CORE]
        if not eligible(r) or e.category not in ('bolt','nut','washer') or any(v is None or not math.isfinite(v) for v in values):
            return {'prediction':'SKIPPED','score':None}
        model = self.bundle['model']; x = np.asarray([values],dtype=float)
        return {'prediction':'MISSING' if model.predict(x)[0] else 'PRESENT','score':float(model.predict_proba(x)[0,1])}

def eligible(r):
    return r.visibility=='VISIBLE' and not r.evidence.quality_issue and r.evidence.bbox_xywh is not None

def disagreement(r, ml):
    return r.presence in ('PRESENT','MISSING') and ml['prediction'] in ('PRESENT','MISSING') and r.presence!=ml['prediction']

class Supervisor:
    def __init__(self, model=None, vision_factory=None, sam_factory=None, budget=12, runtime='langgraph'):
        if not 0<=budget<=100: raise ValueError('Budget must be 0..100 tool calls per image')
        if runtime not in ('langgraph','python'): raise ValueError('Unknown workflow runtime')
        self.model=model; self.vision_factory=vision_factory; self.sam_factory=sam_factory
        self.budget=budget; self.runtime=runtime; self._vision=None; self._sam=None

    def inspect(self, results, rows, cad, real, ids, valid, folder, aligned=True):
        """One image, isolated state; model instances may be cached across images."""
        byid={r.stencil_id:r for r in results}; rowid={r['stencil_id']:r for r in rows}
        graph=assembly_graph(results)
        def assess(state):
            queue=[]; trace=[]; targets=[]
            for r in results:
                row=rowid[r.stencil_id]; ml={'prediction':'SKIPPED','score':None}
                if aligned and eligible(r) and self.model is not None:
                    ml=self.model(r)
                row['agent']={'baseline_presence':r.presence,'ml':ml,'disagreement':disagreement(r,ml),'tools':{},'review':False}
                row['vision']={'state':'SKIPPED','reason':'Not selected by adaptive policy'}
                if not aligned or not eligible(r): continue
                a=row['agent']; score=ml['score']
                priority=0 if a['disagreement'] else 1 if r.presence=='UNCERTAIN' else 2 if r.presence=='MISSING' or r.anomaly=='DETECTED' else 3 if score is not None and .4<=score<=.6 else None
                if priority is not None: targets.append((priority,r.stencil_id))
            # Each target gets a cheap scale check first. Neural peers provide
            # actual comparison context, not synthetic or invented peer values.
            seen=set()
            def add(tool,i,why):
                if (tool,i) not in seen:
                    seen.add((tool,i)); queue.append((tool,i,why))
            for _,i in sorted(targets):
                add('multiscale',i,'Uncertainty, anomaly, borderline score or disagreement')
                if self.vision_factory is not None:
                    add('dino',i,'Target visual evidence')
                    r=byid[i]; w=min(r.evidence.bbox_xywh[2:]); peers=[]
                    for j in graph.neighbors(i):
                        p=byid[j]
                        if eligible(p) and p.presence=='PRESENT' and p.anomaly!='DETECTED' and p.evidence.peer_group==r.evidence.peer_group and .5<=min(p.evidence.bbox_xywh[2:])/w<=2:
                            peers.append(j)
                    for j in sorted(peers)[:2]: add('dino',j,f'Comparable peer for {i}')
            return {'rows':rows,'queue':queue,'trace':trace,'used':0}

        def route(state):
            return 'execute' if state['queue'] and state['used']<self.budget else 'finish'

        def execute(state):
            tool,i,why=state['queue'][0]; queue=list(state['queue'][1:]); row=rowid[i]; r=byid[i]; start=time.perf_counter()
            outcome='COMPUTED'; detail={}
            try:
                if tool=='multiscale':
                    from backend.inspection.detectors.vision import make_region
                    reg=make_region(cad,real,ids,valid,r.evidence)
                    gray=cv2.cvtColor(reg.real,cv2.COLOR_RGB2GRAY)
                    # Compare edge support at two native/upscaled resolutions; diagnostic only.
                    supports=[]
                    for scale in (1,2):
                        shape=(gray.shape[1]*scale,gray.shape[0]*scale)
                        g=cv2.resize(gray,shape,interpolation=cv2.INTER_LINEAR)
                        m=cv2.resize(reg.expected.astype(np.uint8),shape,interpolation=cv2.INTER_NEAREST)
                        v=cv2.resize(reg.valid.astype(np.uint8),shape,interpolation=cv2.INTER_NEAREST)
                        boundary=(m-cv2.erode(m,np.ones((3,3),np.uint8))).astype(bool)&v.astype(bool)
                        edges=cv2.Canny(cv2.GaussianBlur(g,(5,5),0),20,50); edges[~v.astype(bool)]=0
                        d=cv2.distanceTransform(255-edges,cv2.DIST_L2,3)
                        supports.append(float((d[boundary]<=3*scale).mean()) if boundary.any() else None)
                    detail={'edge_support_native':supports[0],'edge_support_2x':supports[1]}
                elif tool=='dino':
                    if self._vision is None: self._vision=self.vision_factory()
                    detail=self._vision.inspect(cad,real,ids,valid,r.evidence,folder/'vision'/str(i))
                    row['vision']=detail; outcome=detail.get('state','SKIPPED')
                    # Request candidate geometry only for unresolved visible targets,
                    # after actual feature computation, not for every peer.
                    if self.sam_factory is not None and outcome=='COMPUTED' and (row['agent']['disagreement'] or r.presence=='UNCERTAIN' or r.anomaly=='DETECTED'):
                        queue.append(('sam',i,'Unresolved target requires candidate geometry'))
                elif tool=='sam':
                    from backend.inspection.detectors.vision import make_region,choose_candidate
                    from PIL import Image
                    if self._sam is None: self._sam=self.sam_factory()
                    reg=make_region(cad,real,ids,valid,r.evidence)
                    if not reg.valid[reg.expected].all(): raise ValueError('Invalid expected pixels')
                    observed=reg.real.copy(); observed[~reg.valid]=127
                    masks,scores=self._sam.candidates(observed,reg.box)
                    choice=choose_candidate(masks,scores,reg.expected,reg.valid)
                    if choice is None: outcome='SKIPPED'; detail={'reason':'No valid candidate'}
                    else:
                        idx,overlap,coverage,ratio=choice; m=masks[idx]; ys,xs=np.nonzero(m); x,y=reg.origin
                        detail={'candidate_index':idx,'predicted_mask_quality':float(scores[idx]),'expected_iou':overlap,'valid_fraction':coverage,'area_ratio':ratio,'candidate_centroid_xy':[float(xs.mean()+x),float(ys.mean()+y)],'candidate_bbox_xywh':[int(xs.min()+x),int(ys.min()+y),int(np.ptp(xs)+1),int(np.ptp(ys)+1)],'identity_verified':False}
                        dest=folder/'vision'/str(i); dest.mkdir(parents=True,exist_ok=True)
                        Image.fromarray(m.astype(np.uint8)*255).save(dest/'candidate_mask.png')
                        row['vision']['sam']=detail
                else: raise ValueError('Unknown tool')
            except (RuntimeError,ValueError,OSError,ImportError) as exc:
                outcome='ERROR'; detail={'reason':str(exc)}
            row['agent']['tools'][tool]={'state':outcome,'detail':detail}
            event={'step':state['used']+1,'tool':tool,'stencil_id':i,'reason':why,'outcome':outcome,'elapsed_seconds':round(time.perf_counter()-start,6)}
            return {'queue':queue,'used':state['used']+1,'trace':state['trace']+[event]}

        def finish(state):
            final,g=fuse(results,rows); guarded=[]
            for original,r,row in zip(results,final,rows):
                a=row['agent']
                # No new decisive presence claims from the unvalidated adaptive policy.
                if original.presence=='UNCERTAIN' and r.presence=='PRESENT':
                    r=original; row['fusion']['action']='REVIEW_PROVISIONAL_PROMOTION'
                if a['disagreement']:
                    r=replace(r,presence='UNCERTAIN',status='ANOMALOUS' if r.anomaly=='DETECTED' else 'UNCERTAIN',reason=r.reason+'; experimental ML disagreement requires human review')
                a['review']=r.status in ('UNCERTAIN','ANOMALOUS') or r.presence=='UNCERTAIN'
                a['final_presence']=r.presence
                row.update(presence=r.presence,status=r.status,anomaly=r.anomaly,reason=r.reason)
                guarded.append(r)
            return {'final':guarded,'graph':g}

        if self.runtime=='langgraph':
            from langgraph.graph import StateGraph, START, END
            workflow=StateGraph(State)
            workflow.add_node('assess',assess); workflow.add_node('execute',execute); workflow.add_node('finish',finish)
            workflow.add_edge(START,'assess'); workflow.add_conditional_edges('assess',route,{'execute':'execute','finish':'finish'}); workflow.add_conditional_edges('execute',route,{'execute':'execute','finish':'finish'}); workflow.add_edge('finish',END)
            state=workflow.compile().invoke({},config={'recursion_limit':self.budget+10})
        else:
            state=assess({})
            while route(state)=='execute': state.update(execute(state))
            state.update(finish(state))
        report={'runtime':self.runtime,'budget':self.budget,'used':state['used'],'stop_reason':'budget_exhausted' if state['queue'] else 'queue_complete','remaining_tasks':len(state['queue']),'tool_counts':dict(Counter(t['tool'] for t in state['trace'])),'trace':state['trace'],'review_ids':[r['stencil_id'] for r in rows if r['agent']['review']]}
        return state['final'],state['graph'],report
