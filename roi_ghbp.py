"""Cropped two-level Night Rail GHBP and its transpose for the HA half-turn splits."""

import ctypes
from functools import cache
from pathlib import Path

import cupy as cp
import numpy as np
from roi_bp import CROP_SIZE, GRID_SIZE, SINO_SHAPE

GROUPS = 81
TILE = np.array([736, 40])


@cache
def library(lanczos):
    name = 'libroi_ghbp_lanczos3.so' if lanczos else 'libroi_ghbp.so'
    lib = ctypes.CDLL(str(Path(__file__).resolve().parent / '.build' / name))
    ptr = ctypes.c_void_p
    lib.gh_geometry.argtypes = [ptr, ctypes.c_float] + [ptr] * 4
    lib.gh_geometry.restype = ctypes.c_int
    lib.gh_run.argtypes = [ctypes.c_int] * 3 + [ptr] * 9
    lib.gh_run.restype = ctypes.c_int
    return lib


class HierarchicalBackprojector:
    def __init__(self, angles, axis, origins, interpolation):
        if interpolation not in ('linear', 'keys_cubic', 'lanczos3'):
            raise ValueError(interpolation)
        self._lib = library(interpolation == 'lanczos3')
        self.higher_order = interpolation != 'linear'
        self.count = len(origins)
        # Match reconstruct.project: GHBP uses the opposite angular sign to FBP.
        theta = -np.ascontiguousarray(angles, dtype='f')
        if theta.shape != (SINO_SHAPE[0],) or not np.isfinite(theta).all() or not np.isfinite(axis):
            raise ValueError('Invalid GHBP geometry')
        xy = np.asarray(origins)
        if not (
            0 < self.count <= 65535 // GROUPS
            and xy.shape == (self.count, 2)
            and np.issubdtype(xy.dtype, np.integer)
        ):
            raise ValueError('Expected integer ROI origins')
        if (xy < 0).any() or (xy > GRID_SIZE - CROP_SIZE).any():
            raise ValueError('Outside reconstruction grid')
        projection = np.empty((len(theta), 12), 'f')
        transform = np.empty((GROUPS, 2, 3), 'f')
        inverse = np.empty_like(transform)
        size = np.empty(2, 'i')
        status = self._lib.gh_geometry(
            theta.ctypes.data,
            axis,
            projection.ctypes.data,
            transform.ctypes.data,
            inverse.ctypes.data,
            size.ctypes.data,
        )
        if status:
            raise ValueError('Unsupported native hierarchy')
        # Project the four corners into each intermediate grid. The affine map
        # puts every sampled point inside their bounding rectangle.
        corners = xy[:, None, :] + np.array([[0, 0], [0, 255], [255, 0], [255, 255]]) - GRID_SIZE // 2
        corners = np.concatenate([corners[:, :, ::-1], np.ones((*corners.shape[:2], 1))], axis=2)
        coords = np.einsum('rki,gji->rgkj', corners, inverse)[:, :, :, ::-1]
        low, high = coords.min(2), coords.max(2)
        starts = np.floor((low + high - TILE) / 2).astype('i')
        if (
            (low - starts < 2).any()
            or (high - starts > TILE - 3).any()
            or (starts < 0).any()
            or (starts + TILE > size).any()
        ):
            raise ValueError('Insufficient halo or ROI too close to the reconstruction rim')
        self.arrays = [
            cp.asarray(np.ascontiguousarray(a), blocking=True)
            for a in (projection, transform, inverse, xy.astype('i'), starts)
        ]
        self.shape = (self.count, CROP_SIZE, CROP_SIZE)

    def _apply(self, x, reverse):
        if (
            x.shape != (self.shape if reverse else SINO_SHAPE)
            or x.dtype != cp.float32
            or x.device != self.arrays[0].device
        ):
            raise ValueError('Expected matching float32 GPU input')
        x = cp.ascontiguousarray(x)
        tiles = (
            cp.zeros((self.count, GROUPS, *TILE[::-1]), 'f')
            if reverse
            else cp.empty((self.count, GROUPS, *TILE[::-1]), 'f')
        )
        sino = cp.zeros(SINO_SHAPE, 'f') if reverse else x
        crops = x if reverse else cp.empty(self.shape, 'f')
        status = self._lib.gh_run(
            self.higher_order,
            reverse,
            self.count,
            *(a.data.ptr for a in (*self.arrays, tiles, sino, crops)),
            cp.cuda.get_current_stream().ptr,
        )
        if status:
            raise cp.cuda.runtime.CUDARuntimeError(status)
        return sino if reverse else crops

    def forward(self, sino):
        return self._apply(sino, False)

    def adjoint(self, crops):
        return self._apply(crops, True)
