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
    args=parser.parse_args()
    try:
        refs={}
        for spec in args.reference:
            key,sep,value=spec.partition('=')
            if not sep or not key or not value or key in refs: raise ValueError('Use unique ASSEMBLY=FILENAME references')
            refs[key]=value
        thresholds=Thresholds(**json.loads(args.thresholds.read_text(encoding='utf-8-sig'))) if args.thresholds else Thresholds()
        vision=None
        if args.vision!='off':
            from backend.inspection.detectors.vision import VisionEngine
            vision=VisionEngine(args.device,args.vision=='dino-sam',args.offline)
        run(args.dataset,args.out,refs,thresholds,args.min_pixels,vision=vision,fusion=args.fusion)
    except (ValueError,OSError,TypeError,ImportError,RuntimeError) as exc:
        print(f'Inspection error: {exc}',file=sys.stderr); return 1
    return 0


if __name__=='__main__': raise SystemExit(main())
