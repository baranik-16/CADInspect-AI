"""Lock source groups, then evaluate paired synthetic evidence ablations locally."""
import argparse
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from research.phase4 import BINARY, CORE, DEFECTS, HEAD, NEURAL, STRESS_CONTROLS, dump, logistic_model, numeric, read_csv, sha256, write_csv
from research.phase11 import metrics


DINO, SAM = NEURAL[:2], NEURAL[2:]
FEATURES = {
    'classical_ml': CORE,
    'classical_head_ml': CORE+HEAD,
    'classical_dino_ml': CORE+DINO,
    'classical_sam_ml': CORE+SAM,
    'classical_dino_sam_ml': CORE+DINO+SAM,
    'classical_head_dino_sam_ml': CORE+HEAD+DINO+SAM,
}
THRESHOLDS = {'binary': .5, 'selective_present_max': .35, 'selective_missing_min': .65}
IDENTITY_FIELDS = ('assembly', 'source_image', 'source_id', 'stencil_id', 'defect', 'label', 'source_approval')
CLASSES = ('PRESENT', 'MISSING')


def locked_inputs(generated, seed):
    manifest_path = generated/'manifest.json'
    features_path = generated/'features.csv'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    feature_hash = sha256(features_path)
    if manifest.get('revision') != 'phase4-provenance-v2' or not manifest.get('stress_controls'):
        raise ValueError('Generate features with Phase 4 --stress-controls before locking')
    if manifest['features_sha256'] != feature_hash:
        raise ValueError('Feature file differs from its generation manifest')
    generated_rows = {row['sample_id']: row for row in manifest['records']}
    rows = read_csv(features_path)
    if (len(rows) != len(manifest['records']) or len(rows) != len(generated_rows)
            or {row['sample_id'] for row in rows} != generated_rows.keys()):
        raise ValueError('Feature and generation sample identities must match exactly')

    assets = {}
    photo_groups = {}
    for asset in manifest['source_assets']:
        key = asset['assembly'], asset['image']
        if key in assets:
            raise ValueError('Duplicated source asset record')
        assets[key] = asset
        photo = asset['photo_sha256']
        if photo_groups.setdefault(photo, key[0]) != key[0]:
            raise ValueError('An identical source photograph appears in multiple assembly groups')
    by_source = {}
    by_identity = {}
    by_assembly = {}
    for row in rows:
        recorded = generated_rows[row['sample_id']]
        if any(row[field] != str(recorded[field]) for field in IDENTITY_FIELDS):
            raise ValueError('Feature identity or label differs from its generation record')
        defect, group, image = row['defect'], row['assembly'], row['source_image']
        if ((group, image) not in assets or defect not in (*DEFECTS, *STRESS_CONTROLS)
                or row['label'] != STRESS_CONTROLS.get(defect, BINARY.get(defect, ''))
                or row['source_approval'] not in ('MANUAL', 'PROVISIONAL')):
            raise ValueError('Sample label or source provenance is invalid')
        identity = (group.casefold(), image.casefold(), int(row['stencil_id']))
        source = row['source_id'].casefold()
        if (by_source.setdefault(source, identity) != identity
                or by_identity.setdefault(identity, source) != source
                or by_assembly.setdefault(group.casefold(), group) != group):
            raise ValueError('Conflicting source identity or assembly group')

    by_id = {row['sample_id']: row for row in rows}
    folds = []
    for held_out in sorted(by_assembly.values()):
        train = [row for row in rows if row['assembly'] != held_out and row['defect'] in BINARY
                 and not row['quality_issue']]
        standard = [row for row in rows if row['assembly'] == held_out and row['defect'] in BINARY]
        stress = [row for row in rows if row['assembly'] == held_out and row['defect'] in STRESS_CONTROLS]
        if any({row['label'] for row in subset} != set(CLASSES) for subset in (train, standard, stress)):
            raise ValueError('Each training, standard test and stress test fold needs both classes')
        train_sources = {row['source_id'] for row in train}
        test_sources = {row['source_id'] for row in standard+stress}
        if train_sources & test_sources:
            raise ValueError('Source components may not cross the train/test boundary')
        folds.append({'held_out': held_out, 'train_sources': sorted(train_sources), 'test_sources': sorted(test_sources),
                      **{f'{key}_samples': sorted(row['sample_id'] for row in subset)
                         for key, subset in [('train', train), ('standard', standard), ('stress', stress)]}})
    if len(folds) < 2:
        raise ValueError('At least two assembly groups are required')
    lock = {'revision': 'phase4-ablation-v1', 'seed': seed, 'thresholds': THRESHOLDS,
            'features': {name: list(fields) for name, fields in FEATURES.items()},
            'features_sha256': feature_hash, 'generation_manifest_sha256': sha256(manifest_path),
            'dataset_archive_sha256': manifest['dataset_archive_sha256'],
            'source_manifest_sha256': manifest['source_manifest_sha256'],
            'generation_seed': manifest['seed'], 'vision': manifest['vision'],
            'source_approval_counts': dict(Counter(row['source_approval'] for row in rows)),
            'unlabelled_rows_excluded': sum(not row['label'] for row in rows), 'folds': folds}
    return lock, by_id


def write_lock(generated, out, seed=42):
    lock, _ = locked_inputs(generated, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as file:
        json.dump(lock, file, indent=2, allow_nan=False)
    print(f'Locked {len(lock["folds"])} assembly folds in {out}')


def evaluate(generated, lock_path, out):
    locked = json.loads(lock_path.read_text(encoding='utf-8'))
    lock, by_id = locked_inputs(generated, locked['seed'])
    if locked != lock:
        raise ValueError('Input fingerprints, fixed policy or fold membership differ from the lock')
    paths = [out/name for name in ('predictions.csv', 'metrics.csv', 'evaluation.json')]
    if any(path.exists() for path in paths):
        raise ValueError('Choose an empty evaluation destination to preserve previous results')

    predictions = []
    timing = []
    for fold in lock['folds']:
        held_out = fold['held_out']
        train = [by_id[key] for key in fold['train_samples']]
        standard = [by_id[key] for key in fold['standard_samples']]
        stress = [by_id[key] for key in fold['stress_samples']]
        test = standard+stress
        is_stress = {row['sample_id'] for row in stress}

        def record(row, variant, predicted, score=None, available=None, expected=None):
            predictions.append(dict(variant=variant, held_out=held_out,
                                    partition='stress' if row['sample_id'] in is_stress else 'standard',
                                    sample_id=row['sample_id'], source_id=row['source_id'],
                                    defect=row['defect'], truth=row['label'], predicted=predicted,
                                    uncalibrated_missing_score=score, available_features=available,
                                    total_features=expected, quality_issue=row['quality_issue']))

        for row in test:
            record(row, 'structural_rules', row['baseline_prediction'])
            record(row, 'structural_without_head', row['baseline_without_head'])
        y = [int(row['label'] == 'MISSING') for row in train]
        eligible = [row for row in test if not row['quality_issue']]
        for name, fields in FEATURES.items():
            X_train = numeric(train, fields)
            X_test = numeric(eligible, fields).reshape(len(eligible), len(fields))
            if not np.isfinite(X_train).any(axis=0).all():
                raise ValueError(f'{name}: feature entirely unavailable in training for {held_out}')
            started = perf_counter()
            model = logistic_model(lock['seed'])
            model.fit(X_train, y)
            fit_seconds = perf_counter()-started
            started = perf_counter()
            scores = model.predict_proba(X_test)[:, 1] if len(eligible) else []
            timing.append(dict(variant=name, held_out=held_out, fit_seconds=fit_seconds,
                               predict_seconds=perf_counter()-started))
            measured = {row['sample_id']: (float(score), int(np.isfinite(values).sum()))
                        for row, score, values in zip(eligible, scores, X_test)}
            for row in test:
                score, available = measured.get(row['sample_id'], (None, 0))
                full = selective = 'UNCERTAIN'
                if score is not None:
                    full = 'MISSING' if score > THRESHOLDS['binary'] else 'PRESENT'
                    if score >= THRESHOLDS['selective_missing_min']:
                        selective = 'MISSING'
                    elif score <= THRESHOLDS['selective_present_max']:
                        selective = 'PRESENT'
                record(row, name, full, score, available, len(fields))
                record(row, f'{name}_selective', selective, score, available, len(fields))
    groups = {}
    for row in predictions:
        pair = row['truth'], row['predicted']
        keys = [(row['variant'], row['held_out'], row['partition']),
                (row['variant'], None, row['partition']),
                (row['variant'], None, row['defect'])]
        for key in keys:
            groups.setdefault(key, []).append(pair)
    summary = [dict(variant=name, held_out=fold, partition=partition, **metrics(pairs))
               for (name, fold, partition), pairs in groups.items()]
    out.mkdir(parents=True, exist_ok=True)
    write_csv(paths[0], predictions)
    write_csv(paths[1], summary)
    dump(paths[2], {'synthetic_only': True, 'lock_sha256': sha256(lock_path), 'estimator': 'balanced logistic regression',
                    'runtime': {package: version(package) for package in ('numpy', 'scikit-learn', 'opencv-python-headless')},
                    'model_fit_and_predict_seconds': timing, 'results': summary})
    print(f'Evaluated {len(predictions)} paired decisions across {len(lock["folds"])} locked folds')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    lock = commands.add_parser('lock')
    run = commands.add_parser('evaluate')
    for command in (lock, run):
        command.add_argument('generated', type=Path)
        command.add_argument('--out', type=Path, required=True)
    lock.add_argument('--seed', type=int, default=42)
    run.add_argument('--lock', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'lock':
        write_lock(args.generated, args.out, args.seed)
    else:
        evaluate(args.generated, args.lock, args.out)


if __name__ == '__main__':
    main()
