import json
import zipfile
import numpy as np
import pytest
from PIL import Image
from backend.inspection.ingestion.dataset_loader import ComponentSpec, dataset_root, discover, parse_mapping
from backend.inspection.ingestion.mask_decoder import decode_mask, load_image
from backend.inspection.components.extractor import extract_components
from backend.inspection.analyze import analyze


def test_red_channel(tmp_path):
    a = np.zeros((3, 4, 3), dtype=np.uint8)
    a[1,2,0] = 24
    path = tmp_path/'mask.bmp'
    Image.fromarray(a).save(path)
    assert decode_mask(path)[1,2] == 24


def test_wrong_channel(tmp_path):
    a = np.zeros((3,4,3), dtype=np.uint8)
    a[1,2,1] = 24
    p = tmp_path/'mask.png'
    Image.fromarray(a).save(p)
    with pytest.raises(ValueError, match='red channel'):
        decode_mask(p)


def test_visibility_and_geometry():
    ids = np.zeros((20,20), dtype=np.uint8)
    ids[3:8,4:10] = 1
    ids[18,18] = 2
    specs = tuple(ComponentSpec(i,str(i),0) for i in (1,2,3))
    a,b,c = extract_components(ids, specs, 5)
    assert a.bbox_xywh == (4,3,6,5)
    assert a.centroid_xy == (6.5,5.0)
    assert a.pixel_area == 30
    assert b.visibility == 'LOW_RESOLUTION'
    assert c.visibility == 'NOT_VISIBLE'
    assert c.bbox_xywh is None


def test_unknown_id():
    with pytest.raises(ValueError, match='Unmapped'):
        extract_components(np.array([[2]],dtype=np.uint8), (ComponentSpec(1,'bolt',0),))


def test_duplicate_mapping(tmp_path):
    p = tmp_path/'0000.json'
    row = {'StencilValue':1,'Name':'bolt','NodeId':0}
    p.write_text(json.dumps({'mask.bmp':[row,row]}))
    with pytest.raises(ValueError, match='duplicate'):
        parse_mapping(p)


def test_alpha(tmp_path):
    a = np.full((2,2,4),255,dtype=np.uint8)
    a[0,0,3] = 0
    p = tmp_path/'image.png'
    Image.fromarray(a).save(p)
    _, valid = load_image(p)
    assert not valid[0,0] and valid.sum() == 3


def test_zip_traversal(tmp_path):
    p = tmp_path/'bad.zip'
    with zipfile.ZipFile(p,'w') as z:
        z.writestr('../outside.txt','bad')
    with pytest.raises(ValueError, match='Unsafe'):
        with dataset_root(p):
            pass


def test_end_to_end(tmp_path):
    root = tmp_path/'input'
    root.mkdir()
    (root/'0000.json').write_text(json.dumps({'wrong.bmp':[{'StencilValue':1,'Name':'bolt','NodeId':0}]}))
    a = np.zeros((20,20,3), dtype=np.uint8)
    a[5:15,5:15,0] = 1
    Image.fromarray(a).save(root/'Mask_00_00.bmp')
    Image.fromarray(a).save(root/'FG_00.png')
    Image.fromarray(a).save(root/'BG_00.png')
    Image.fromarray(a).save(root/'BG_00_TestImage.png')
    out = tmp_path/'out'
    result = analyze(root,out)
    assert result[0]['visible'] == 1 and result[0]['warnings']
    assert (out/'assembly_01'/'cad_stencil_overlay.png').exists()
    assert (out/'assembly_01'/'change_diagnostics.csv').exists()
