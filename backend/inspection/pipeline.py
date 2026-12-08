"""End-to-end Phase 1 CPU inspection; CAD-only is the default."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import json
import time
from PIL import Image
from backend.inspection.ingestion.dataset_loader import dataset_root,discover
from backend.inspection.ingestion.mask_decoder import decode_mask,load_image
from backend.inspection.components.extractor import extract_components
from backend.inspection.registration.alignment import register,project_ids,project_cad,align_reference
from backend.inspection.detectors.classical_cv import inspect_components
from backend.inspection.fusion.decision_engine import decide,Thresholds
from backend.inspection.fusion.evidence import Evidence, category, peer_group
from backend.inspection.visualization.overlays import render
from backend.inspection.analyze import write_csv


def run(source:Path, output:Path, references=None, thresholds=Thresholds(), min_pixels=100, vision=None, fusion=False, agent=None, *, progress=None):
    references=references or {}; output.mkdir(parents=True,exist_ok=True); summary=[]
    with dataset_root(source) as root:
        assemblies=discover(root)
        unknown=set(references)-{a.assembly_id for a in assemblies}
        if unknown: raise ValueError(f'Unknown reference assembly: {sorted(unknown)}')
        for ai,a in enumerate(assemblies,1):
            ids=decode_mask(a.mask); cad,_=load_image(a.cad)
            if cad.shape[:2]!=ids.shape: raise ValueError('CAD/mask dimensions differ')
            components=extract_components(ids,a.specs,min_pixels)
            ref_path=None; reference=ref_valid=None
            if a.assembly_id in references:
                ref_path=next((p for p in a.real_images if p.name==references[a.assembly_id]),None)
                if ref_path is None: raise ValueError(f'Unknown reference image for {a.assembly_id}')
                reference,ref_valid=load_image(ref_path)
                if reference.shape!=cad.shape: raise ValueError('Reference/CAD dimensions differ')
            for p in a.real_images:
                start=time.perf_counter(); real,valid=load_image(p)
                alignment=register(ids,real,valid); projected=project_ids(ids,alignment)
                aligned_ref=rv=None; ref_info=None
                mode='cad_only'
                if ref_path is not None and p!=ref_path and alignment.accepted:
                    aligned_ref,rv,ref_info=align_reference(reference,ref_valid,real,valid)
                    if aligned_ref is not None: mode='reference_assisted'
                if alignment.accepted:
                    evidence = inspect_components(projected, real, valid, components, aligned_ref, rv,
                                                  area_scale=alignment.area_scale)
                else:
                    evidence = [Evidence(c.stencil_id, category(c.name), peer_group(c.name), 0., None,
                                         quality_issue='Registration rejected') for c in components]
                results=[decide(c,e,evidence,alignment,thresholds) for c,e in zip(components,evidence)]
                counts=dict(Counter(r.status for r in results)); presence_counts=dict(Counter(r.presence for r in results))
                overall='FAIL' if presence_counts.get('MISSING',0) else ('REVIEW' if any(r.status!='PRESENT' for r in results) else 'PASS')
                out=output/f'assembly_{ai:02d}'/p.stem; out.mkdir(parents=True,exist_ok=True)
                rows=[asdict(r) for r in results]
                for row, c, e in zip(rows, components, evidence):
                    row['expected_regions'] = {'cad_bbox_xywh': c.bbox_xywh,
                                               'photo_bbox_xywh': e.projected_bbox_xywh}
                if vision is not None or agent is not None:
                    aligned_cad = project_cad(cad, alignment)
                if vision is not None:
                    for row,e in zip(rows,evidence):
                        if not alignment.accepted:
                            row['vision']={'state':'SKIPPED','reason':'Registration rejected'}
                        else:
                            row['vision']=vision.inspect(aligned_cad,real,projected,valid,e,out/'vision'/str(e.stencil_id))
                agent_report=None
                if agent is not None:
                    results, graph, agent_report=agent.inspect(results,rows,aligned_cad,real,projected,valid,out,alignment.accepted)
                    (out/'assembly_graph.json').write_text(json.dumps(graph,indent=2),encoding='utf-8')
                    (out/'agent_trace.json').write_text(json.dumps(agent_report,indent=2,allow_nan=False),encoding='utf-8')
                    counts=dict(Counter(r.status for r in results)); presence_counts=dict(Counter(r.presence for r in results))
                    overall='FAIL' if presence_counts.get('MISSING',0) else ('REVIEW' if any(r.status!='PRESENT' for r in results) else 'PASS')
                elif fusion:
                    from backend.inspection.fusion.hybrid import fuse
                    results, graph = fuse(results, rows)
                    (out/'assembly_graph.json').write_text(json.dumps(graph,indent=2),encoding='utf-8')
                    counts=dict(Counter(r.status for r in results)); presence_counts=dict(Counter(r.presence for r in results))
                    overall='FAIL' if presence_counts.get('MISSING',0) else ('REVIEW' if any(r.status!='PRESENT' for r in results) else 'PASS')
                flat=[{**{k:v for k,v in r.items() if k not in ('evidence','vision','fusion','agent','expected_regions')},**{f'evidence_{k}':v for k,v in r['evidence'].items()}} for r in rows]
                if vision is not None or agent is not None:
                    for f,row in zip(flat,rows):
                        v=row['vision']; sam=v.get('sam') or {}
                        for key in ('state','reason','aligned_cosine','local_cosine','patch_weight'):
                            f['vision_'+key]=v.get(key)
                        for key in ('expected_iou','predicted_mask_quality','valid_fraction','area_ratio','candidate_centroid_xy','candidate_bbox_xywh'):
                            f['sam_'+key]=sam.get(key)
                if fusion or agent is not None:
                    for f,row in zip(flat,rows):
                        f.update({f'fusion_{k}':v for k,v in row['fusion'].items()})
                if agent is not None:
                    for f,row in zip(flat,rows):
                        audit=row['agent']; f.update(agent_baseline_presence=audit['baseline_presence'],agent_ml_prediction=audit['ml']['prediction'],agent_ml_score=audit['ml']['score'],agent_disagreement=audit['disagreement'],agent_review=audit['review'],agent_tools=','.join(audit['tools']))
                write_csv(out/'components.csv',flat)
                Image.fromarray(render(cad,ids,results)).save(out/'cad_inspection.png')
                if alignment.accepted: Image.fromarray(render(real,projected,results,physical=True)).save(out/'real_inspection.png')
                else: Image.fromarray(real).save(out/'real_inspection.png')
                rec={'assembly_id':a.assembly_id,'image':p.name,'mode':mode,'reference':ref_path.name if ref_path else None,'reference_alignment':ref_info,'alignment':asdict(alignment),'thresholds':asdict(thresholds),'min_pixels':min_pixels,'counts':counts,'presence_counts':presence_counts,'overall':overall,'elapsed_seconds':round(time.perf_counter()-start,3),'output_folder':f'assembly_{ai:02d}/{p.stem}'}
                if fusion:
                    rec['fusion']={'policy':'provisional_peer_relative','actions':dict(Counter(r['fusion']['action'] for r in rows))}
                if vision is not None:
                    rec['vision']={**vision.metadata(),'coverage':dict(Counter(r['vision']['state'] for r in rows))}
                if agent_report is not None:
                    rec['agent']={k:v for k,v in agent_report.items() if k not in ('trace','transitions')}
                (out/'inspection.json').write_text(json.dumps({**rec,'components':rows},indent=2,allow_nan=False),encoding='utf-8')
                summary.append(rec)
                if progress is not None:
                    progress(len(summary))
                print(f'{a.assembly_id} / {p.name}: {overall} {counts} [{mode}]',flush=True)
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    return summary
