"""Explicit-axis image access. Coordinates are zero-based pixels, never µm."""
from functools import lru_cache
import numpy as np
import tifffile
from .core import resolve


class Images:
    def __init__(self, cfg):
        self.cfg = cfg

    @lru_cache(maxsize=2)
    def stack(self, fov, mask=False):
        source = self.cfg['sources'][fov]
        path = source.get('mask' if mask else 'image')
        if not path:
            return None
        path = resolve(self.cfg, path)
        arr = np.load(path, mmap_mode='r', allow_pickle=False) if path.suffix == '.npy' else tifffile.imread(path)
        axes = source['axes']
        if arr.ndim != len(axes):
            raise ValueError(f'{path}: shape {arr.shape} disagrees with axes {axes}')
        if mask and (not np.issubdtype(arr.dtype, np.integer) or np.any(arr < 0)):
            raise ValueError('Masks must contain nonnegative integer instance labels')
        # Canonical TZYX order, inserting singleton axes only.
        if 'T' not in axes:
            arr = arr[None]
            axes = 'T' + axes
        if 'Z' not in axes:
            arr = arr[:, None]
        return arr

    def validate(self, row):
        image = self.stack(row['FOV'])
        t, z, y, x = image.shape
        if not (row['frame_index'] < t and row['best_z'] < z and
                0 <= row['centroid_y'] < y and 0 <= row['centroid_x'] < x):
            raise ValueError(f"Detection outside image bounds: {row['nucleus_id']}")
        mask = self.stack(row['FOV'], True)
        if mask is not None and mask.shape != image.shape:
            raise ValueError('Mask and image shapes must match')

    def plane(self, row, mask=False):
        arr = self.stack(row['FOV'], mask)
        return None if arr is None else arr[row['frame_index'], row['best_z']]
