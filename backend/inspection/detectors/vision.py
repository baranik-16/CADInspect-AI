"""Optional local pretrained visual evidence. No model output is a presence probability."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import numpy as np
import cv2
from PIL import Image

DINO_ID = 'facebook/dinov2-small'
SAM_ID = 'facebook/sam-vit-base'
MIN_CANDIDATE_VALID_FRACTION = .95


@dataclass(frozen=True)
class Region:
    origin: tuple[int, int]
    cad: np.ndarray
    real: np.ndarray
    expected: np.ndarray
    valid: np.ndarray
    box: tuple[int, int, int, int]


def make_region(cad, real, projected, valid, evidence):
    x, y, w, h = evidence.bbox_xywh
    pad = max(12, int(max(w, h) * .35))
    l, t = max(0, x-pad), max(0, y-pad)
    r, b = min(real.shape[1], x+w+pad), min(real.shape[0], y+h+pad)
    expected = projected[t:b, l:r] == evidence.stencil_id
    # Keep only the dominant region used by the classical detector.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(expected.astype(np.uint8))
    if len(stats) < 2:
        raise ValueError('Empty expected region')
    expected = labels == (1 + int(np.argmax(stats[1:, 4])))
    return Region((l,t), cad[t:b,l:r], real[t:b,l:r], expected, valid[t:b,l:r], (x-l,y-t,x+w-l,y+h-t))


def mask_iou(a, b):
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b)/union) if union else 0.0


def compare_features(expected_features, observed_features, mask, valid):
    """Mask-weighted aligned patch cosine, and local best-match cosine (3x3)."""
    h,w = expected_features.shape[:2]
    a = expected_features / np.maximum(np.linalg.norm(expected_features,axis=-1,keepdims=True),1e-8)
    b = observed_features / np.maximum(np.linalg.norm(observed_features,axis=-1,keepdims=True),1e-8)
    weights = cv2.resize(mask.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA)
    usable = cv2.resize(valid.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA)>=.95
    weights *= usable
    if weights.sum() < .5:
        raise ValueError('Insufficient valid patch coverage')
    aligned = np.sum(a*b,axis=-1).clip(-1,1)
    best = np.full((h,w),-1.,dtype=np.float32)
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            ys=slice(max(0,-dy),min(h,h-dy)); xs=slice(max(0,-dx),min(w,w-dx))
            yt=slice(max(0,dy),min(h,h+dy)); xt=slice(max(0,dx),min(w,w+dx))
            sim=np.sum(a[ys,xs]*b[yt,xt],axis=-1)
            best[ys,xs]=np.maximum(best[ys,xs],np.where(usable[yt,xt],sim,-1))
    return float(np.sum(aligned*weights)/weights.sum()), float(np.sum(best*weights)/weights.sum()), aligned, weights


class DinoEncoder:
    def __init__(self, device, offline=False):
        import torch
        from transformers import AutoModel
        self.torch=torch; self.device=device
        self.model=AutoModel.from_pretrained(DINO_ID,local_files_only=offline,use_safetensors=True).eval().to(device)
        self.revision=getattr(self.model.config,'_commit_hash',None)
        self.cache={}

    def encode(self, image, cache=False):
        # Resize the complete crop, not a center crop; preserve coordinate mapping.
        h,w=image.shape[:2]; scale=min(336/max(h,w), 3.0)
        ph=max(2,round(h*scale/14)); pw=max(2,round(w*scale/14))
        resized=cv2.resize(image,(pw*14,ph*14),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
        key=hashlib.sha256(resized.tobytes()+str(resized.shape).encode()).digest()
        if cache and key in self.cache: return self.cache[key]
        x=self.torch.from_numpy(resized.copy()).permute(2,0,1).float()/255
        mean=self.torch.tensor([.485,.456,.406])[:,None,None]; std=self.torch.tensor([.229,.224,.225])[:,None,None]
        with self.torch.inference_mode():
            tokens=self.model(pixel_values=((x-mean)/std).unsqueeze(0).to(self.device)).last_hidden_state[0,1:]
        result=tokens.float().cpu().numpy().reshape(ph,pw,-1)
        if cache:
            if len(self.cache)>=128: self.cache.pop(next(iter(self.cache)))
            self.cache[key]=result
        return result


class SamSegmenter:
    def __init__(self, device, offline=False):
        import torch
        from transformers import SamModel, SamProcessor
        self.torch=torch; self.device=device
        self.processor=SamProcessor.from_pretrained(SAM_ID,local_files_only=offline)
        self.model=SamModel.from_pretrained(SAM_ID,local_files_only=offline,use_safetensors=True).eval().to(device)
        self.revision=getattr(self.model.config,'_commit_hash',None)

    def candidates(self, image, box):
        # Crop-level prompting keeps small components visible at SAM input resolution.
        inputs=self.processor(images=Image.fromarray(image),input_boxes=[[list(box)]],return_tensors='pt')
        sizes=inputs['original_sizes']; reshaped=inputs['reshaped_input_sizes']
        model_inputs={k:v.to(self.device) for k,v in inputs.items() if k not in ('original_sizes','reshaped_input_sizes')}
        with self.torch.inference_mode():
            out=self.model(**model_inputs,multimask_output=True)
        masks=self.processor.image_processor.post_process_masks(out.pred_masks.cpu(),sizes,reshaped)[0][0].numpy().astype(bool)
        scores=out.iou_scores[0,0].float().cpu().numpy()
        return masks,scores


def choose_candidate(masks, scores, expected, valid):
    """Rank candidates with valid image support by geometry and model quality."""
    expected_area = np.count_nonzero(expected)
    if not expected_area or not np.any(expected & valid):
        return None
    options=[]
    for i,(mask,score) in enumerate(zip(masks,scores)):
        mask=np.asarray(mask,dtype=bool)
        if mask.shape!=expected.shape or not mask.any() or not np.isfinite(score): continue
        coverage=float(valid[mask].mean())
        if coverage < MIN_CANDIDATE_VALID_FRACTION:
            continue
        overlap=mask_iou(mask & valid,expected & valid)
        ratio=float(mask.sum()/expected_area)
        options.append((.65*overlap+.35*float(np.clip(score,0,1)),i,overlap,coverage,ratio))
    if not options: return None
    _,i,overlap,coverage,ratio=max(options)
    return i,overlap,coverage,ratio


class VisionEngine:
    def __init__(self, device='auto', sam=False, offline=False):
        import torch
        self.device=('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
        if self.device=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA requested but unavailable')
        self.dino=DinoEncoder(self.device,offline)
        self.sam=SamSegmenter(self.device,offline) if sam else None

    def metadata(self):
        return {'device':self.device,'dino_model':DINO_ID,'dino_revision':self.dino.revision,'sam_model':SAM_ID if self.sam else None,'sam_revision':self.sam.revision if self.sam else None,'policy':'evidence_only'}

    def inspect(self,cad,real,projected,valid,evidence,folder):
        if evidence.quality_issue or evidence.bbox_xywh is None:
            return {'state':'SKIPPED','reason':evidence.quality_issue or 'No bounding box'}
        region=make_region(cad,real,projected,valid,evidence)
        if region.valid.mean()<.9 or not region.valid[region.expected].all():
            return {'state':'SKIPPED','reason':'Invalid pixels in expected region or excessive crop transparency'}
        observed=region.real.copy(); observed[~region.valid]=127
        a=self.dino.encode(region.cad,cache=True); b=self.dino.encode(observed)
        try:
            cosine,local,heat,weights=compare_features(a,b,region.expected,region.valid)
        except ValueError as exc:
            return {'state':'SKIPPED','reason':str(exc)}
        folder.mkdir(parents=True,exist_ok=True)
        Image.fromarray(region.cad).save(folder/'cad_crop.png')
        Image.fromarray(observed).save(folder/'real_crop.png')
        Image.fromarray(region.expected.astype(np.uint8)*255).save(folder/'expected_mask.png')
        h,w=region.expected.shape
        heat=cv2.resize(np.uint8(np.clip((1-heat)/2,0,1)*255),(w,h),interpolation=cv2.INTER_NEAREST)
        Image.fromarray(heat).save(folder/'feature_distance.png')
        result={'state':'COMPUTED','origin_xy':region.origin,'crop_wh':[w,h],'aligned_cosine':cosine,'local_cosine':local,'patch_weight':float(weights.sum()),'sam':None}
        if self.sam is not None:
            masks,scores=self.sam.candidates(observed,region.box)
            choice=choose_candidate(masks,scores,region.expected,region.valid)
            if choice is not None:
                i,overlap,coverage,ratio=choice; m=masks[i]
                Image.fromarray(m.astype(np.uint8)*255).save(folder/'candidate_mask.png')
                ys,xs=np.nonzero(m)
                result['sam']={'candidate_index':i,'predicted_mask_quality':float(scores[i]),'expected_iou':overlap,'valid_fraction':coverage,'area_ratio':ratio,'candidate_centroid_xy':[float(xs.mean()+region.origin[0]),float(ys.mean()+region.origin[1])],'candidate_bbox_xywh':[int(xs.min()+region.origin[0]),int(ys.min()+region.origin[1]),int(np.ptp(xs)+1),int(np.ptp(ys)+1)],'identity_verified':False}
        return result
