"""Explicit-axis image access. Coordinates are zero-based pixels, never µm.

Scalar images are returned in canonical TZYX order. Multichannel images (axes
containing C) are returned in canonical TZCYX order; masks never have a C axis.
"""
from functools import lru_cache
import numpy as np
import tifffile
from .core import resolve, mask_axes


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
        axes = mask_axes(source['axes']) if mask else source['axes']
        if arr.ndim != len(axes):
            raise ValueError(f'{path}: shape {arr.shape} disagrees with axes {axes}')
        if mask and (not np.issubdtype(arr.dtype, np.integer) or
                     (np.issubdtype(arr.dtype, np.signedinteger) and np.any(arr < 0))):
            raise ValueError('Masks must contain nonnegative integer instance labels')
        # Canonical TZ(C)YX order, inserting singleton axes only (views, no copies).
        for axis in 'TZ':
            if axis not in axes:
                arr = arr[None]
                axes = axis + axes
        target = 'TZCYX' if 'C' in axes else 'TZYX'
        return arr.transpose([axes.index(a) for a in target])

    def channels(self, fov):
        """Channel names for a multichannel source, else None."""
        source = self.cfg['sources'][fov]
        if 'C' not in source['axes']:
            return None
        count = self.stack(fov).shape[2]
        names = source.get('channels') or [f'channel {i}' for i in range(count)]
        return list(names)

    def validate(self, row):
        image = self.stack(row['FOV'])
        multichannel = image.ndim == 5
        t, z = image.shape[:2]
        y, x = image.shape[-2:]
        if not (row['frame_index'] < t and row['best_z'] < z and
                0 <= row['centroid_y'] < y and 0 <= row['centroid_x'] < x):
            raise ValueError(f"Detection outside image bounds: {row['nucleus_id']}")
        source = self.cfg['sources'][row['FOV']]
        if multichannel:
            for key in ('channels', 'colormaps'):
                if source.get(key) is not None and len(source[key]) != image.shape[2]:
                    raise ValueError(f'{key} must list one entry per image channel ({image.shape[2]})')
        mask = self.stack(row['FOV'], True)
        spatial = image.shape[:2] + image.shape[-2:]
        if mask is not None and mask.shape != spatial:
            raise ValueError('Mask and image shapes must match (masks have no channel axis)')

    def spatial_shape(self, fov):
        """TZYX shape of a source, ignoring any channel axis."""
        shape = self.stack(fov).shape
        return shape[:2] + shape[-2:]

    def plane(self, row, mask=False):
        """YX plane (scalar/mask) or CYX planes (multichannel) at the row's frame and best z."""
        arr = self.stack(row['FOV'], mask)
        return None if arr is None else arr[row['frame_index'], row['best_z']]
