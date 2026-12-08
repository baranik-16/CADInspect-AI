import numpy as np
import pytest
from research.phase6 import shape, measure, diagnostic, contour_candidate

def rect(x=20,y=20,w=30,h=15):
    m=np.zeros((100,100),bool); m[y:y+h,x:x+w]=True; return m

def test_translation():
    q=measure(rect(),rect(25,32)); assert q['dx_px']==5 and q['dy_px']==12 and q['displacement_px']==13

def test_size():
    assert measure(rect(),rect(w=15,h=15))['area_ratio']==.5

def test_symmetry():
    assert shape(rect(w=20,h=20))['angle_deg'] is None

def test_empty():
    with pytest.raises(ValueError): shape(np.zeros((20,20),bool))

def test_screen():
    assert diagnostic(rect(),rect(30,20))['position_flag']=='REVIEW_DEVIATION'
    assert diagnostic(rect(),rect(30,20),residual=6)['position_flag']=='REVIEW_UNCERTAIN'


def test_candidate_overlapping_a_repeated_peer_is_rejected():
    from research.phase6 import usable_candidate
    expected=rect()
    foreign=rect(38,20)
    competing=foreign.astype(np.uint8)*2
    valid=np.ones_like(expected)
    assert usable_candidate(expected,expected,valid)
    assert usable_candidate(foreign,expected,valid)
    assert not usable_candidate(foreign,expected,valid,competing)

def test_contour():
    m=rect(); rgb=np.full((100,100,3),30,np.uint8); rgb[m]=220
    result=contour_candidate(rgb,m,np.ones_like(m)); assert result is not None and measure(m,result)['iou']>.7

def test_blank():
    m=rect(); assert contour_candidate(np.zeros((100,100,3),np.uint8),m,np.ones_like(m)) is None

def test_reference_translation():
    from research.phase6 import reference_candidate
    m=rect(); rng=np.random.default_rng(42); ref=np.full((100,100,3),40,np.uint8); ref[m]=rng.integers(50,230,(m.sum(),3),dtype=np.uint8)
    target=np.full_like(ref,40); target[rect(27,25)]=ref[m]
    candidate,score=reference_candidate(target,ref,m)
    assert candidate is not None and score>.95
    assert measure(rect(27,25),candidate)['displacement_px']<2
