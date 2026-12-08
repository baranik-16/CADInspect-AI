"""Budgeted inspection supervisor. ML remains advisory; geometry is not identity."""
from collections import Counter
from dataclasses import replace
from typing import Literal, TypedDict
import math
import time
import cv2
import numpy as np
from backend.inspection.fusion.hybrid import assembly_graph, fuse

Tool = Literal["multiscale", "dino", "sam"]


class Action(TypedDict):
    tool: Tool
    stencil_id: int
    reason: str


class State(TypedDict, total=False):
    plan: Action | None
    pending: int
    trace: list[dict]
    transitions: list[dict]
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
        self.unavailable: dict[Tool, str] = {}

    def inspect(self, results, rows, cad, real, ids, valid, folder, aligned=True):
        """One image, isolated state; model instances may be cached across images."""
        byid={r.stencil_id:r for r in results}; rowid={r['stencil_id']:r for r in rows}
        graph=assembly_graph(results)
        targets = {}
        peers_by_target = {}

        def transition(state, phase, **fields):
            return [*state.get('transitions', []), {'phase': phase, 'after_step': state.get('used', 0), **fields}]

        def assess(state):
            for r in results:
                row=rowid[r.stencil_id]; ml={'prediction':'SKIPPED','score':None}
                if aligned and eligible(r) and self.model is not None:
                    try:
                        ml=self.model(r)
                    except (RuntimeError, ValueError, OSError) as exc:
                        ml={'prediction':'SKIPPED','score':None,'reason':str(exc)}
                row['agent']={'baseline_presence':r.presence,'ml':ml,'disagreement':disagreement(r,ml),'tools':{},'review':False}
                row['vision']={'state':'SKIPPED','reason':'Not selected by adaptive policy'}
                if not aligned or not eligible(r): continue
                a=row['agent']; score=ml['score']
                priority=0 if a['disagreement'] else 1 if r.presence=='UNCERTAIN' else 2 if r.presence=='MISSING' or r.anomaly=='DETECTED' else 3 if score is not None and .4<=score<=.6 else None
                if priority is not None:
                    i = r.stencil_id
                    targets[i] = priority
                    width = min(r.evidence.bbox_xywh[2:])
                    peers_by_target[i] = sorted(
                        (j for j in graph.neighbors(i) if eligible(byid[j])
                         and byid[j].presence=='PRESENT' and byid[j].anomaly!='DETECTED'
                         and byid[j].evidence.peer_group==r.evidence.peer_group
                         and .5<=min(byid[j].evidence.bbox_xywh[2:])/width<=2),
                        key=lambda j: (graph.edges[i, j]['distance_px'], j),
                    )
            return {'trace': [], 'used': 0, 'transitions': transition(state, 'assess', targets=sorted(targets))}

        def plan(state):
            available = {'multiscale': True, 'dino': self.vision_factory is not None, 'sam': self.sam_factory is not None}
            options = {}

            def offer(priority, tool, i, reason):
                if not available[tool] or tool in self.unavailable:
                    return
                previous = rowid[i]['agent']['tools'].get(tool)
                if previous and not (previous['state']=='ERROR' and previous.get('retryable') and previous['attempts']==1):
                    return
                score = priority + (2 if previous else 0)
                action = Action(tool=tool, stencil_id=i, reason=reason)
                key = tool, i
                if key not in options or score < options[key][0]:
                    options[key] = score, action

            for i, priority in targets.items():
                row = rowid[i]
                tools = row['agent']['tools']
                vision = row['vision']
                scale_check = tools.get('multiscale')
                score = vision.get('aligned_cosine')
                offer(3*priority, 'multiscale', i, 'Check unresolved structural evidence')
                if scale_check is None:
                    continue
                unstable = scale_check['verification']=='STRUCTURAL_INSTABILITY'
                offer(3*priority+1-int(unstable), 'dino', i, 'Scale evidence disagrees' if unstable else 'Acquire target visual evidence')
                if vision['state']!='COMPUTED' or score is None:
                    continue
                peers = peers_by_target[i]
                comparable = [rowid[j]['vision'].get('aligned_cosine') for j in peers]
                computed = [value for value in comparable if value is not None and value>0]
                if len(peers)>=2 and len(computed)<2:
                    for j in peers:
                        offer(3*priority+2, 'dino', j, f'Comparable present peer for {i}; need two measured scores')
                ratio = score/float(np.median(computed)) if len(computed)>=2 else None
                r = byid[i]
                if (r.presence=='UNCERTAIN' or row['agent']['disagreement'] or r.anomaly=='DETECTED') and (ratio is None or ratio>=.65):
                    offer(3*priority+3, 'sam', i, 'Check candidate shape after target visual evidence')
            choice = min(options.values(), key=lambda item: (item[0], item[1]['stencil_id'], item[1]['tool']))[1] if options else None
            return {'plan':choice,'pending':len(options),'transitions':transition(
                state, 'plan', candidate=choice, alternatives=len(options), remaining_budget=self.budget-state['used'])}

        def route(state):
            return 'execute' if state['plan'] and state['used']<self.budget else 'finish'

        def execute(state):
            action = state['plan']
            assert action is not None
            tool,i,why=action['tool'],action['stencil_id'],action['reason']
            row=rowid[i]; r=byid[i]; start=time.perf_counter()
            outcome='COMPUTED'; detail={}
            retryable = False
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
                initializing = (tool=='dino' and self._vision is None) or (tool=='sam' and self._sam is None)
                if initializing:
                    self.unavailable[tool] = str(exc)
                retryable = not initializing and isinstance(exc, RuntimeError)
            attempts = row['agent']['tools'].get(tool,{}).get('attempts',0)+1
            row['agent']['tools'][tool]={'state':outcome,'detail':detail,'attempts':attempts,'retryable':retryable}
            used = state['used']+1
            event={'step':used,'tool':tool,'stencil_id':i,'reason':why,'outcome':outcome,
                   'elapsed_seconds':round(time.perf_counter()-start,6),'remaining_budget':self.budget-used}
            return {'used':used,'trace':state['trace']+[event]}

        def verify(state):
            event = state['trace'][-1]
            row = rowid[event['stencil_id']]
            observation = row['agent']['tools'][event['tool']]
            detail = observation['detail']
            if event['outcome']=='ERROR':
                verdict = 'RETRY_ELIGIBLE' if observation['retryable'] and observation['attempts']==1 else 'UNAVAILABLE'
            elif event['outcome']!='COMPUTED':
                verdict = 'NO_OBSERVATION'
            elif event['tool']=='multiscale':
                native, upscaled = detail.get('edge_support_native'), detail.get('edge_support_2x')
                verdict = ('NO_OBSERVATION' if native is None or upscaled is None else
                           'STRUCTURAL_INSTABILITY' if abs(native-upscaled)>=.20 else 'STRUCTURAL_DIAGNOSTIC')
            elif event['tool']=='dino':
                score = detail.get('aligned_cosine')
                verdict = 'PEER_CONTEXT_REQUIRED' if isinstance(score,(float,int)) and -1<=score<=1 else 'INVALID_SCORE'
                if verdict=='INVALID_SCORE':
                    row['vision']={'state':'SKIPPED','reason':'Invalid DINO similarity'}
                    detail = observation['detail'] = {'reason':'Nonfinite or out-of-range similarity'}
            else:
                verdict = 'UNVERIFIED_CANDIDATE'
            observation['verification'] = verdict
            return {'transitions': transition(state,'verify',stencil_id=event['stencil_id'],
                    tool=event['tool'],outcome=event['outcome'],attempts=observation['attempts'],
                    verification=verdict,detail=detail)}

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
            return {'final':guarded,'graph':g,'transitions':transition(state,'finish',
                    review_ids=[r['stencil_id'] for r in rows if r['agent']['review']])}

        if self.runtime=='langgraph':
            from langgraph.graph import StateGraph, START, END
            workflow=StateGraph(State)
            for name,node in (('assess',assess),('plan',plan),('execute',execute),('verify',verify),('finish',finish)):
                workflow.add_node(name,node)
            workflow.add_edge(START,'assess'); workflow.add_edge('assess','plan')
            workflow.add_conditional_edges('plan',route,{'execute':'execute','finish':'finish'})
            workflow.add_edge('execute','verify'); workflow.add_edge('verify','plan'); workflow.add_edge('finish',END)
            state=workflow.compile().invoke({},config={'recursion_limit':3*self.budget+10})
        else:
            state=assess({})
            state.update(plan(state))
            while route(state)=='execute':
                state.update(execute(state))
                state.update(verify(state))
                state.update(plan(state))
            state.update(finish(state))
        report={'runtime':self.runtime,'revision':'adaptive_evidence_v2','budget':self.budget,'used':state['used'],
                'stop_reason':'budget_exhausted' if state['pending'] else 'queue_complete','remaining_tasks':state['pending'],
                'tool_counts':dict(Counter(t['tool'] for t in state['trace'])),'trace':state['trace'],
                'transitions':state['transitions'],'unavailable_tools':dict(self.unavailable),
                'review_ids':[r['stencil_id'] for r in rows if r['agent']['review']]}
        return state['final'],state['graph'],report
