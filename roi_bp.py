"""CuPy backprojection and its transpose for 256-pixel HA crops."""

import ctypes
from functools import cache
from pathlib import Path

import cupy as cp
import numpy as np


SINO_SHAPE = (6500, 2528)
GRID_SIZE = 4635
CROP_SIZE = 256


@cache
def _native(lanczos):
    name = "libroi_bp_lanczos3.so" if lanczos else "libroi_bp.so"
    lib = ctypes.CDLL(str(Path(__file__).resolve().parent / ".build" / name))
    lib.roi_angle_components.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.roi_angle_components.restype = None
    for name in ("roi_backproject", "roi_backproject_adjoint"):
        kernel = getattr(lib, name)
        kernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        kernel.restype = ctypes.c_int
    return lib


class Backprojector:
    """Map one parity of already-filtered detector rows to crops of the native FBP slice."""

    def __init__(self, angles, axis, origins, interpolation):
        if interpolation not in ("linear", "keys_cubic", "lanczos3"):
            raise ValueError(f"Unsupported ROI interpolation {interpolation!r}")
        angles = np.ascontiguousarray(angles, dtype=np.float32)
        axis = np.float32(axis)
        if angles.shape != SINO_SHAPE[:1] or not np.isfinite(angles).all() or not np.isfinite(axis):
            raise ValueError("Expected 6500 finite angles and a finite rotation center")
        origins = np.asarray(origins)
        if (
            origins.ndim != 2
            or origins.shape[1] != 2
            or not 1 <= len(origins) <= 65535
            or not np.issubdtype(origins.dtype, np.integer)
            or np.any(origins < 0)
            or np.any(origins > GRID_SIZE - CROP_SIZE)
        ):
            raise ValueError("Expected integer (x, y) origins within the reconstruction grid")

        self._lib = _native(interpolation == "lanczos3")
        components = np.empty((len(angles), 2), dtype=np.float32)
        self._lib.roi_angle_components(angles.ctypes.data, components.ctypes.data, len(angles))
        self._angles = cp.asarray(components, blocking=True)
        self._origins = cp.asarray(origins, dtype=cp.int32, blocking=True)
        self._shape = (len(origins), CROP_SIZE, CROP_SIZE)
        self._axis = axis
        self._higher_order = interpolation != "linear"

    def _apply(self, source, source_shape, output, kernel):
        if not isinstance(source, cp.ndarray) or source.dtype != cp.float32 or source.shape != source_shape:
            raise ValueError(f"Expected a float32 CuPy array of shape {source_shape}")
        if source.device != self._origins.device or output.device != source.device:
            raise ValueError("The input, geometry, and current device must use the same GPU")
        source = cp.ascontiguousarray(source)
        status = kernel(
            source.data.ptr,
            output.data.ptr,
            self._angles.data.ptr,
            self._origins.data.ptr,
            self._shape[0],
            self._axis,
            self._higher_order,
            cp.cuda.get_current_stream().ptr,
        )
        if status:
            raise cp.cuda.runtime.CUDARuntimeError(status)
        return output

    def forward(self, sino):
        """Backproject a (6500, 2528) sinogram to one (256, 256) image per origin."""
        crops = cp.empty(self._shape, dtype=cp.float32)
        return self._apply(sino, SINO_SHAPE, crops, self._lib.roi_backproject)

    def adjoint(self, crops):
        """Scatter crop values to their weighted detector bins on the current stream."""
        sino = cp.zeros(SINO_SHAPE, dtype=cp.float32)
        return self._apply(crops, self._shape, sino, self._lib.roi_backproject_adjoint)
