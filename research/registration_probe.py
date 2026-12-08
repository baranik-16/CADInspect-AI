"""Replay known image-space perturbations on local inspection photographs."""
import argparse
import json
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from backend.inspection.ingestion.dataset_loader import dataset_root, discover
from backend.inspection.ingestion.mask_decoder import decode_mask, load_image
from backend.inspection.registration.alignment import register


# Translations are pixels on the probe grid. Angles are degrees.
CASES = {
    'native': (0., 1., 0., 0.),
    'translation': (0., 1., 8., -6.),
    'rotation_enlarged': (5., 1.035, 4., -3.),
    'rotation_reduced': (-5., .96, -7., 5.),
    'out_of_envelope': (18., 1.15, 0., 0.),
}
MATCH_PX = 4.


def probe(dataset):
    rows = []
    with dataset_root(dataset) as root:
        for assembly in discover(root):
            source_ids = decode_mask(assembly.mask)
            height, width = source_ids.shape
            factor = min(1., 1000 / max(width, height))
            size = (max(1, round(width*factor)), max(1, round(height*factor)))
            ids = cv2.resize(source_ids, size, interpolation=cv2.INTER_NEAREST_EXACT)
            x, y, w, h = cv2.boundingRect((ids != 0).astype(np.uint8))
            anchors = np.array([[x, y, 1], [x+w-1, y, 1], [x, y+h-1, 1], [x+w-1, y+h-1, 1]])
            for photo in assembly.real_images:
                rgb, valid = load_image(photo)
                if valid.shape != source_ids.shape:
                    raise ValueError(f'Photo and stencil dimensions differ: {photo.name}')
                rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
                valid = cv2.resize(valid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
                for label, (angle, scale, dx, dy) in CASES.items():
                    injected = cv2.getRotationMatrix2D(((size[0]-1)/2, (size[1]-1)/2), angle, scale)
                    injected[:, 2] += (dx, dy)
                    image = cv2.warpAffine(rgb, injected, size, borderMode=cv2.BORDER_REFLECT_101)
                    opaque = cv2.warpAffine(valid, injected, size, flags=cv2.INTER_NEAREST).astype(bool)
                    alignment = register(ids, image, opaque)
                    rms = None
                    if alignment.accepted:
                        fitted = getattr(alignment, 'cad_to_photo', None) or ((1, 0, alignment.dx), (0, 1, alignment.dy))
                        error = anchors @ (np.asarray(fitted) - injected).T
                        rms = float(np.sqrt(np.square(error).sum(axis=1).mean()))
                    rows.append({'assembly': assembly.assembly_id, 'image': photo.name, 'case': label,
                                 'method': alignment.method, 'accepted': alignment.accepted,
                                 'corner_rms_px': rms, 'reason': alignment.reason})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = probe(args.dataset)
    summary = {}
    for label in CASES:
        batch = [row for row in rows if row['case'] == label]
        errors = [row['corner_rms_px'] for row in batch if row['accepted']]
        summary[label] = {'total': len(batch), 'accepted': len(errors),
                          'accepted_within_4_px': sum(error <= MATCH_PX for error in errors),
                          'median_accepted_corner_rms_px': median(errors) if errors else None}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'summary': summary, 'rows': rows}, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
