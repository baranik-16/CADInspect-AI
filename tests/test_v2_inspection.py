import json
from dataclasses import asdict

import cv2
import numpy as np
import pytest
from PIL import Image

from backend.inspection.components.extractor import extract_components
from backend.inspection.detectors.classical_cv import inspect_component, inspect_components
from backend.inspection.fusion.decision_engine import decide
from backend.inspection.ingestion.dataset_loader import ComponentSpec, discover
from backend.inspection.pipeline import run
from backend.inspection.registration.alignment import Alignment, project_cad, project_ids, register


def assembly_scene():
    ids = np.zeros((420, 560), np.uint8)
    exterior = np.array([[120, 98], [386, 86], [453, 158], [411, 328], [175, 339], [110, 265]])
    cv2.fillPoly(ids, [exterior], 1)
    cv2.circle(ids, (215, 174), 22, 2, -1)
    ids[212:232, 320:342] = 3
    cad = np.repeat(np.where(ids, 176, 35).astype(np.uint8)[..., None], 3, axis=2)
    return ids, cad


@pytest.mark.parametrize(('angle', 'scale', 'shift'), [(5., 1.035, (4, -3)), (-5., .96, (-7, 5))])
def test_similarity_recovers_known_component_projection(angle, scale, shift):
    ids, cad = assembly_scene()
    expected_transform = cv2.getRotationMatrix2D((280., 210.), angle, scale)
    expected_transform[:, 2] += shift
    photo = cv2.warpAffine(cad, expected_transform, ids.shape[1::-1], borderValue=(35, 35, 35))
    valid = np.ones_like(ids, dtype=bool)

    alignment = register(ids, photo, valid)
    assert alignment.accepted and alignment.method == 'similarity', alignment
    assert alignment.cad_to_photo and alignment.photo_to_cad
    forward = np.vstack((alignment.cad_to_photo, (0, 0, 1)))
    inverse = np.vstack((alignment.photo_to_cad, (0, 0, 1)))
    np.testing.assert_allclose(inverse @ forward, np.eye(3), atol=1e-8)
    points = np.array([[120., 98., 1.], [411., 328., 1.], [215., 174., 1.]])
    assert np.linalg.norm(points @ (alignment.matrix-expected_transform).T, axis=1).max() < 3.

    projected = project_ids(ids, alignment)
    assert set(np.unique(projected)) == {0, 1, 2, 3}
    expected_ids = cv2.warpAffine(ids, expected_transform, ids.shape[1::-1], flags=cv2.INTER_NEAREST)
    for stencil in (2, 3):
        observed, expected = projected == stencil, expected_ids == stencil
        assert (observed & expected).sum() / (observed | expected).sum() > .85


def test_out_of_range_and_clutter_reject_without_projection():
    ids, cad = assembly_scene()
    transformed = cv2.warpAffine(cad, cv2.getRotationMatrix2D((280., 210.), 18., 1.15),
                                 ids.shape[1::-1], borderValue=(35, 35, 35))
    rng = np.random.default_rng(164)
    clutter = rng.integers(0, 256, cad.shape, dtype=np.uint8)
    for photo in (transformed, clutter):
        result = register(ids, photo, np.ones_like(ids, dtype=bool))
        assert not result.accepted and result.cad_to_photo is None
        np.testing.assert_array_equal(project_ids(ids, result), ids)


def test_competing_exterior_placements_abstain():
    ids = np.zeros((400, 700), dtype=np.uint8)
    cv2.rectangle(ids, (300, 70), (380, 330), 1, -1)
    photo = np.full((*ids.shape, 3), 25, dtype=np.uint8)
    for dx in (-6, 6):
        cv2.rectangle(photo, (300+dx, 70), (380+dx, 330), (175, 175, 175), 2)
    alignment = register(ids, photo, np.ones_like(ids, dtype=bool))
    assert not alignment.accepted and alignment.cad_to_photo is None
    assert 'Competing' in alignment.reason
    assert alignment.cost_margin_px is not None and alignment.cost_margin_px < .1


def test_legacy_report_translation_still_projects_continuous_and_id_rasters():
    ids, cad = assembly_scene()
    legacy = Alignment(**dict(dx=4, dy=-3, coverage=.9, median_residual_px=1, accepted=True,
                              method='translation', reason='legacy'))
    np.testing.assert_array_equal(project_ids(ids, legacy)[171, 219], ids[174, 215])
    np.testing.assert_array_equal(project_cad(cad, legacy)[171, 219], cad[174, 215])


def test_bright_rim_with_dark_core_cannot_establish_presence():
    ids = np.zeros((140, 140), np.uint8)
    cv2.circle(ids, (70, 70), 25, 1, -1)
    image = np.full((*ids.shape, 3), 100, dtype=np.uint8)
    cv2.circle(image, (70, 70), 25, (200, 200, 200), -1)
    cv2.circle(image, (70, 70), 19, (35, 35, 35), -1)
    component, = extract_components(ids, (ComponentSpec(1, 'Bolt_1', 0),))
    evidence = inspect_component(ids, image, np.ones_like(ids, bool), component)
    assert evidence.edge_support >= .42 and evidence.interior_range >= 28 and evidence.highlight_contrast >= 15
    result = decide(component, evidence, [evidence], Alignment(0, 0, 1, 0, True, 'identity', 'fixture'))
    assert result.presence == 'UNCERTAIN'
    assert 'Dark component core' in result.reason


def test_neighbor_evidence_ignores_speckles_but_excludes_coherent_peer():
    ids = np.zeros((140, 160), np.uint8)
    ids[45:85, 40:80] = 1
    ids[45:85, 83:123] = 2
    image = np.full((*ids.shape, 3), 100, dtype=np.uint8)
    image[ids == 2] = 220
    valid = np.ones_like(ids, dtype=bool)
    specs = (ComponentSpec(1, 'Bolt_1', 0), ComponentSpec(2, 'Bolt_2', 0))
    left, _ = inspect_components(ids, image, valid, extract_components(ids, specs))
    assert left.contour_valid_fraction == 1
    assert left.edge_support == 0

    ids[47:85:4, 80] = 2
    with_speckles, peer = inspect_components(ids, image, valid, extract_components(ids, specs))
    assert peer.connected_regions > 1
    assert with_speckles == left


def write_scene(folder, ids, cad, photo):
    Image.fromarray(cad).save(folder/'FG_00.png')
    Image.fromarray(photo).save(folder/'BG_00.png')
    mask = np.zeros_like(cad)
    mask[..., 0] = ids
    Image.fromarray(mask).save(folder/'Mask_00_00.bmp')
    names = ['Box', 'Bolt_1', 'Bolt_2', 'Hidden bolt']
    (folder/'0000.json').write_text(json.dumps({'Mask_00_00.bmp': [
        {'NodeId': index, 'Name': name, 'StencilValue': index} for index, name in enumerate(names, 1)
    ]}), encoding='utf-8')


def test_pipeline_keeps_frame_specific_regions_and_abstains_when_rejected(tmp_path):
    ids, cad = assembly_scene()
    dataset = tmp_path/'input'
    dataset.mkdir()
    matrix = cv2.getRotationMatrix2D((280., 210.), 5., 1.035)
    photo = cv2.warpAffine(cad, matrix, ids.shape[1::-1], borderValue=(35, 35, 35))
    write_scene(dataset, ids, cad, photo)
    Image.fromarray(np.zeros_like(cad)).save(dataset/'BG_00_blank.png')
    out = tmp_path/'reports'
    summary = run(dataset, out)
    assert len(summary) == 2
    accepted, rejected = (json.loads((out / r['output_folder'] / 'inspection.json').read_text()) for r in summary)
    matrix = Alignment(**accepted['alignment'])
    assert matrix.method == 'similarity'
    photo_ids = project_ids(ids, matrix)
    for row in accepted['components'][:3]:
        regions = row['expected_regions']
        assert regions['cad_bbox_xywh'] == list(cv2.boundingRect((ids == row['stencil_id']).astype(np.uint8)))
        assert regions['photo_bbox_xywh'] == list(cv2.boundingRect((photo_ids == row['stencil_id']).astype(np.uint8)))
    assert all(row['status'] == 'UNCERTAIN' and row['expected_regions']['photo_bbox_xywh'] is None
               for row in rejected['components'][:3])
    assert rejected['components'][3]['status'] == 'NOT_VISIBLE'


def test_common_discovery_rejects_colliding_photo_stems(tmp_path):
    ids, cad = assembly_scene()
    write_scene(tmp_path, ids, cad, cad)
    Image.fromarray(cad).save(tmp_path/'bg_00.jpg')
    with pytest.raises(ValueError, match='stems must be unique'):
        discover(tmp_path)
