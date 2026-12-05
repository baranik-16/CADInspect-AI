"""Phase 0 CLI: inventory, image validation, mask overlay and change diagnostics."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image
from backend.inspection.ingestion.dataset_loader import dataset_root, discover
from backend.inspection.ingestion.mask_decoder import decode_mask, load_image
from backend.inspection.components.extractor import extract_components


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def overlay(cad, ids, components):
    rng = np.random.default_rng(42)
    palette = rng.integers(40, 256, (256,3), dtype=np.uint8)
    image = cad.copy()
    foreground = ids != 0
    image[foreground] = (cad[foreground].astype(np.float32)*.45 + palette[ids[foreground]]*.55).astype(np.uint8)
    for c in components:
        if c.bbox_xywh is None or c.visibility == 'LOW_RESOLUTION':
            continue
        x,y,w,h = c.bbox_xywh
        # Label only reasonably large visible components to reduce clutter.
        if c.pixel_area >= 500:
            cv2.putText(image, str(c.stencil_id), (x+w//2,y+h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,0,0), 5, cv2.LINE_AA)
            cv2.putText(image, str(c.stencil_id), (x+w//2,y+h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255,255,255), 2, cv2.LINE_AA)
    return image


def analyze(source: Path, output: Path, min_pixels: int = 100):
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    with dataset_root(source) as root:
        for index, assembly in enumerate(discover(root), 1):
            out = output / f'assembly_{index:02d}'
            out.mkdir(exist_ok=True)
            ids = decode_mask(assembly.mask)
            cad, cad_valid = load_image(assembly.cad)
            if cad.shape[:2] != ids.shape:
                raise ValueError(f'{assembly.cad}: CAD/mask dimensions differ')
            components = extract_components(ids, assembly.specs, min_pixels)
            rows = [asdict(c) for c in components]
            write_csv(out/'components.csv', rows)
            (out/'components.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
            Image.fromarray(overlay(cad, ids, components)).save(out/'cad_stencil_overlay.png')
            ref_path = next((p for p in assembly.real_images if p.name.casefold() == 'bg_00.png'), None)
            ref, ref_valid = load_image(ref_path) if ref_path else (None, None)
            images = []
            changes = []
            for p in assembly.real_images:
                rgb, valid = load_image(p)
                if rgb.shape[:2] != ids.shape:
                    raise ValueError(f'{p}: physical image/mask dimensions differ; Phase 0 requires same grid')
                images.append({'filename': p.name, 'nonopaque_pixels': int(np.count_nonzero(~valid))})
                if ref is None or p == ref_path:
                    continue
                # Diagnostic only: native-grid comparison, no registration or presence inference.
                diff = np.abs(rgb.astype(np.int16) - ref.astype(np.int16)).mean(axis=2)
                for c in components:
                    if not c.pixel_area:
                        continue
                    region = ids == c.stencil_id
                    usable = region & valid & ref_valid
                    changes.append({'image': p.name, 'reference_candidate': ref_path.name, 'stencil_id': c.stencil_id, 'name': c.name, 'raw_rgb_mae': float(diff[region].mean()), 'opaque_rgb_mae': float(diff[usable].mean()) if usable.any() else None, 'opaque_fraction': float(usable.sum()/c.pixel_area)})
            write_csv(out/'change_diagnostics.csv', changes)
            record = {'assembly_id': assembly.assembly_id, 'width': ids.shape[1], 'height': ids.shape[0], 'mapping': assembly.mapping.name, 'mask': assembly.mask.name, 'cad': assembly.cad.name, 'listed': len(rows), 'visible': sum(c.pixel_area > 0 for c in components), 'not_visible_ids': [c.stencil_id for c in components if not c.pixel_area], 'low_resolution_ids': [c.stencil_id for c in components if c.visibility == 'LOW_RESOLUTION'], 'foreground_pixels': int(np.count_nonzero(ids)), 'cad_nonopaque_pixels': int(np.count_nonzero(~cad_valid)), 'min_pixels_heuristic': min_pixels, 'images': images, 'warnings': list(assembly.warnings), 'output_folder': out.name}
            summary.append(record)
            print(f'{assembly.assembly_id}: {record["listed"]} listed, {record["visible"]} visible, {len(record["not_visible_ids"])} not visible, {len(record["low_resolution_ids"])} low-resolution')
    (output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--out', type=Path, default=Path('outputs/dataset_analysis'))
    parser.add_argument('--min-pixels', type=int, default=100)
    args = parser.parse_args()
    try:
        analyze(args.dataset, args.out, args.min_pixels)
    except (ValueError, OSError) as exc:
        print(f'Dataset error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
