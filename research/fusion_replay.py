"""Replay classical, DINO and SAM fusion on paired local reports."""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from backend.inspection.fusion.evidence import Evidence, InspectionResult
from backend.inspection.fusion.hybrid import fuse
from research.phase4 import dump, sha256, write_csv
from research.phase11 import evaluate


VARIANTS = ('classical', 'dino_only', 'sam_overlap_only', 'guarded_assignment')
DECISION = ('stencil_id', 'presence', 'status', 'anomaly', 'reason')


def local_proposals(results, rows):
    """Ablation that credits each crop independently, allowing shared proposals."""
    proposals = {}
    for result, row in zip(results, rows):
        sam = row['vision'].get('sam') or {}
        if sam.get('candidate_bbox_xywh') and sam.get('valid_fraction', 0) >= .95:
            proposals[result.stencil_id] = {
                'source_stencil': result.stencil_id, 'state': 'MATCHED', 'identity_verified': False,
            }
    return proposals


def replay_image(classical, neural):
    keys = ('assembly_id', 'image', 'alignment', 'mode', 'reference', 'reference_alignment', 'thresholds', 'min_pixels')
    if any(classical[key] != neural[key] for key in keys):
        raise ValueError('Report pair differs in image, registration or classical configuration')
    observed = {row['stencil_id']: row for row in neural['components']}
    expected = classical['components']
    stencils = {row['stencil_id'] for row in expected}
    if len(stencils) != len(expected) or len(observed) != len(neural['components']) or observed.keys() != stencils:
        raise ValueError('Report pair has mismatched or repeated stencil identities')
    for row in expected:
        source = observed[row['stencil_id']]
        if (row['evidence'] != source['evidence'] or row['name'] != source['name']
                or row['visibility'] != source['visibility']):
            raise ValueError('Report pair contains different classical evidence')
    results = [InspectionResult(**{key: row[key] for key in InspectionResult.__dataclass_fields__ if key != 'evidence'},
                                evidence=Evidence(**row['evidence'])) for row in expected]
    paired = {'classical': [{field: row[field] for field in DECISION} for row in expected]}
    for name in VARIANTS[1:]:
        rows = [{'stencil_id': result.stencil_id, 'vision': dict(observed[result.stencil_id]['vision'])}
                for result in results]
        if name == 'dino_only':
            for row in rows:
                row['vision'].pop('sam', None)
        options = {'candidate_assigner': local_proposals} if name == 'sam_overlap_only' else {}
        fused, _ = fuse(results, rows, **options)
        paired[name] = [{**{field: getattr(result, field) for field in DECISION},
                         'fusion': row['fusion']} for result, row in zip(fused, rows)]
    for row in paired['guarded_assignment']:
        if any(row[field] != observed[row['stencil_id']][field] for field in DECISION):
            raise ValueError('Guarded replay did not reproduce saved production decisions')
    return paired


def indexed_reports(folder):
    indexed = {}
    for path in sorted(folder.rglob('inspection.json')):
        report = json.loads(path.read_text(encoding='utf-8'))
        key = report['assembly_id'], report['image']
        if key in indexed:
            raise ValueError(f'Duplicate inspection record: {key}')
        indexed[key] = path, report
    return indexed


def replay(dataset, labels, classical_folder, neural_folder, out):
    if out.exists() and any(out.iterdir()):
        raise ValueError('Choose an empty replay destination to preserve previous results')
    reference, neural = indexed_reports(classical_folder), indexed_reports(neural_folder)
    if not reference or reference.keys() != neural.keys():
        raise ValueError('Classical and neural sources must contain the same nonempty image set')

    provenance = []
    predictions = []
    reports = []
    started = perf_counter()
    for key in sorted(reference):
        ref_path, ref_report = reference[key]
        neural_path, neural_report = neural[key]
        assembly, image = key
        provenance.append({'assembly': assembly, 'image': image,
                           'classical_sha256': sha256(ref_path), 'neural_sha256': sha256(neural_path),
                           'vision': neural_report.get('vision'), 'thresholds': ref_report['thresholds']})
        variants = replay_image(ref_report, neural_report)
        for variant, rows in variants.items():
            reports.append((variant, {'assembly_id': assembly, 'image': image, 'components': rows}))
            for row in rows:
                audit = row.get('fusion') or {}
                match = audit.get('assignment') or {}
                predictions.append({'variant': variant, 'assembly': assembly, 'image': image,
                                    **{field: row[field] for field in DECISION}, 'fusion_action': audit.get('action'),
                                    'association': match.get('state')})
    seconds = perf_counter()-started
    for index, (variant, report) in enumerate(reports):
        path = out/variant/f'{index:04d}'/'inspection.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        dump(path, report)
    write_csv(out/'paired_predictions.csv', predictions)
    evaluate(dataset, labels, [out/variant for variant in VARIANTS], out/'reviewed_subset')
    counts = {variant: dict(Counter(row['status'] for row in predictions if row['variant'] == variant))
              for variant in VARIANTS}
    dump(out/'replay.json', {'dataset_sha256': sha256(dataset), 'labels_sha256': sha256(labels),
                             'elapsed_replay_seconds': seconds, 'status_counts': counts, 'source_reports': provenance})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'labels', 'classical', 'fused', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    replay(args.dataset, args.labels, args.classical, args.fused, args.out)


if __name__ == '__main__':
    main()
