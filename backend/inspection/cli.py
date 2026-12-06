"""Run CAD-guided component inspection from a terminal."""
import argparse
import json
from pathlib import Path
import sys
from backend.inspection.pipeline import run
from backend.inspection.fusion.decision_engine import Thresholds


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('--out',type=Path,default=Path('outputs/inspection'))
    parser.add_argument('--reference',action='append',default=[],metavar='ASSEMBLY=FILENAME',help='Explicit operator-selected known-good photo; repeat for each assembly')
    parser.add_argument('--thresholds',type=Path,help='Optional JSON overriding heuristic thresholds')
    parser.add_argument('--min-pixels',type=int,default=100)
    parser.add_argument('--vision',choices=['off','dino','dino-sam'],default='off')
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--offline',action='store_true',help='Use cached model weights only')
    parser.add_argument('--fusion',action='store_true',help='Enable provisional peer-relative evidence fusion')
    parser.add_argument('--agent',action='store_true',help='Enable adaptive inspection supervisor')
    parser.add_argument('--agent-model',type=Path,help='Trusted local Phase 4 classical model')
    parser.add_argument('--agent-budget',type=int,default=12,help='Maximum tool calls per image')
    parser.add_argument('--agent-runtime',choices=['langgraph','python'],default='langgraph')
    args=parser.parse_args()
    try:
        refs={}
        for spec in args.reference:
            key,sep,value=spec.partition('=')
            if not sep or not key or not value or key in refs: raise ValueError('Use unique ASSEMBLY=FILENAME references')
            refs[key]=value
        thresholds=Thresholds(**json.loads(args.thresholds.read_text(encoding='utf-8-sig'))) if args.thresholds else Thresholds()
        vision=None
        agent=None
        if args.agent:
            if args.fusion: raise ValueError('--agent already includes guarded fusion; omit --fusion')
            from backend.inspection.agents.supervisor import Supervisor, ShadowModel
            from backend.inspection.detectors.vision import VisionEngine, SamSegmenter
            def make_dino(): return VisionEngine(args.device,False,args.offline)
            def make_sam():
                import torch
                device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
                return SamSegmenter(device,args.offline)
            agent=Supervisor(ShadowModel(args.agent_model) if args.agent_model else None,make_dino if args.vision!='off' else None,make_sam if args.vision=='dino-sam' else None,args.agent_budget,args.agent_runtime)
        elif args.vision!='off':
            from backend.inspection.detectors.vision import VisionEngine
            vision=VisionEngine(args.device,args.vision=='dino-sam',args.offline)
        run(args.dataset,args.out,refs,thresholds,args.min_pixels,vision=vision,fusion=args.fusion,agent=agent)
    except (ValueError,OSError,TypeError,ImportError,RuntimeError) as exc:
        print(f'Inspection error: {exc}',file=sys.stderr); return 1
    return 0


if __name__=='__main__': raise SystemExit(main())
