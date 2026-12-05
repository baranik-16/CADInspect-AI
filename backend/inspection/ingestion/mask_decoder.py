"""Decode the supplied red-channel stencil format without interpolation."""
from pathlib import Path
import numpy as np
from PIL import Image


def decode_mask(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode == 'L':
            return np.array(image, dtype=np.uint8)
        if image.mode not in ('RGB', 'RGBA'):
            raise ValueError(f'{path}: unsupported mask mode {image.mode}')
        a = np.asarray(image)
        if np.any(a[..., 1:3]):
            raise ValueError(f'{path}: expected stencil IDs in red channel only')
        return a[..., 0].copy()


def load_image(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return RGB pixels and a boolean validity mask (fully opaque pixels)."""
    with Image.open(path) as image:
        rgba = np.array(image.convert('RGBA'))
    return rgba[..., :3].copy(), rgba[..., 3] == 255
