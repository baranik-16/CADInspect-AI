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
    args=parser.parse_args()
    try:
        refs={}
        for spec in args.reference:
            key,sep,value=spec.partition('=')
            if not sep or not key or not value or key in refs: raise ValueError('Use unique ASSEMBLY=FILENAME references')
            refs[key]=value
        thresholds=Thresholds(**json.loads(args.thresholds.read_text(encoding='utf-8-sig'))) if args.thresholds else Thresholds()
        run(args.dataset,args.out,refs,thresholds,args.min_pixels)
    except (ValueError,OSError,TypeError) as exc:
        print(f'Inspection error: {exc}',file=sys.stderr); return 1
    return 0


if __name__=='__main__': raise SystemExit(main())
