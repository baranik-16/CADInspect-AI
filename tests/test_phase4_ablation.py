import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from research.phase4 import STRESS_CONTROLS, generate, read_csv, sha256, transform, write_csv
from research.phase4_ablation import evaluate, locked_inputs, write_lock


class FixtureVision:
    def metadata(self):
        return {'device': 'test', 'dino_revision': 'fixture', 'sam_revision': 'fixture'}

    def inspect(self, *_):
        return {'aligned_cosine': .5, 'local_cosine': .6, 'sam': {'expected_iou': .7, 'area_ratio': 1.}}


def write_assembly(folder: Path, exterior_gray):
    folder.mkdir(parents=True)
    ids = np.zeros((300, 400), np.uint8)
    ids[48:252, 58:340] = 1
    cv2.circle(ids, (175, 135), 24, 2, -1)
    grayscale = np.where(ids, exterior_gray, 20).astype(np.uint8)
    grayscale[ids == 2] = 165
    photo = np.repeat(grayscale[..., None], 3, axis=2)
    Image.fromarray(photo).save(folder/'FG_00.png')
    Image.fromarray(photo).save(folder/'BG_00.png')
    mask = np.zeros_like(photo)
    mask[..., 0] = ids
    Image.fromarray(mask).save(folder/'Mask_test.png')
    (folder/'0000.json').write_text(json.dumps({'Mask_test.png': [
        {'Name': 'Box', 'StencilValue': 1, 'NodeId': 0}, {'Name': 'Bolt_1', 'StencilValue': 2, 'NodeId': 1},
    ]}), encoding='utf-8')


def test_stress_controls_keep_seed_and_binary_semantics():
    image = np.full((96, 96, 3), 110, dtype=np.uint8)
    mask = np.zeros((96, 96), bool)
    mask[32:64, 32:64] = True
    image[mask] = 200
    for kind in STRESS_CONTROLS:
        first, observed, params = transform(image, mask, kind, np.random.default_rng(42))
        again, expected, repeated = transform(image, mask, kind, np.random.default_rng(42))
        np.testing.assert_array_equal(first, again)
        np.testing.assert_array_equal(observed, expected)
        assert params == repeated
        assert not np.array_equal(first, image)
        assert observed.any() == (STRESS_CONTROLS[kind] == 'PRESENT')


def test_lock_stress_holdout_and_replay_metrics(tmp_path):
    dataset = tmp_path/'dataset'
    write_assembly(dataset/'A', 115)
    write_assembly(dataset/'B', 122)
    sources = tmp_path/'sources.csv'
    write_csv(sources, [dict(assembly=group, image='BG_00.png', stencil_id=2, name='Bolt_1',
                            source_id=group, approved='YES', baseline_prediction='PRESENT')
                        for group in ('A', 'B')])
    generated = tmp_path/'generated'
    generate(dataset, sources, generated, repeats=1, seed=42, vision=FixtureVision(), stress_controls=True)
    rows = read_csv(generated/'features.csv')
    assert len(rows) == 24 and all(row['source_approval'] == 'MANUAL' for row in rows)
    lock, by_id = locked_inputs(generated, 42)
    for fold in lock['folds']:
        assert len(fold['train_samples']) == len(fold['standard_samples']) == 6
        assert len(fold['stress_samples']) == 2
        assert not set(fold['train_sources']) & set(fold['test_sources'])
        assert all(by_id[key]['defect'] not in STRESS_CONTROLS for key in fold['train_samples'])

    lock_path = tmp_path/'split.json'
    write_lock(generated, lock_path)
    with pytest.raises(FileExistsError):
        write_lock(generated, lock_path)
    out = tmp_path/'results'
    evaluate(generated, lock_path, out)
    in_scope = [row for row in read_csv(out/'predictions.csv') if row['variant'] == 'classical_ml']
    assert len(in_scope) == 16 and len({row['sample_id'] for row in in_scope}) == 16
    assert all(row['uncalibrated_missing_score'] for row in in_scope)

    manifest_path = generated/'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    assert manifest['features_sha256'] == sha256(generated/'features.csv')
    manifest['source_assets'][1]['photo_sha256'] = manifest['source_assets'][0]['photo_sha256']
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='identical source photograph'):
        evaluate(generated, lock_path, tmp_path/'duplicate')

    with (generated/'features.csv').open('a', encoding='utf-8') as file:
        file.write('tampered')
    with pytest.raises(ValueError, match='Feature file differs'):
        evaluate(generated, lock_path, tmp_path/'tampered')


def test_generator_rejects_duplicate_sources_before_writing(tmp_path):
    sources = tmp_path/'sources.csv'
    original = dict(assembly='A', image='photo.png', stencil_id=2, name='Bolt_1',
                    source_id='abc', approved='YES', baseline_prediction='PRESENT')
    write_csv(sources, [original, {**original, 'source_id': 'duplicate_identity'}])
    with pytest.raises(ValueError, match='duplicate source identity'):
        generate(tmp_path/'dataset', sources, tmp_path/'out', stress_controls=True)
    assert not (tmp_path/'out').exists()
