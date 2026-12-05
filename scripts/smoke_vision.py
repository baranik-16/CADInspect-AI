"""Run from repository root: python -m scripts.smoke_vision --sam --device cuda"""
import argparse
import numpy as np
from backend.inspection.detectors.vision import VisionEngine


def main():
    p=argparse.ArgumentParser(); p.add_argument('--sam',action='store_true'); p.add_argument('--device',default='auto',choices=['auto','cpu','cuda']); p.add_argument('--offline',action='store_true'); args=p.parse_args()
    v=VisionEngine(args.device,args.sam,args.offline)
    im=np.full((160,200,3),100,np.uint8); im[40:120,60:140]=200
    f=v.dino.encode(im)
    assert f.ndim==3 and np.isfinite(f).all()
    print('DINO patch grid:',f.shape)
    if v.sam:
        masks,scores=v.sam.candidates(im,(60,40,140,120))
        assert masks.ndim==3 and masks.shape[1:]==im.shape[:2] and np.isfinite(scores).all()
        print('SAM candidate masks:',masks.shape,'quality:',scores.tolist())
    print(v.metadata())

if __name__=='__main__': main()
