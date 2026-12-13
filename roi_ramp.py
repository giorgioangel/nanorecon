"""Differentiable singleton-slice ETF gridding and mirrored Ram-Lak filtering."""

import cupy as cp
import numpy as np
from scipy import fft

from reconstruct import DETECTOR_WIDTH, VIEW_COUNT, cfg, root


# Nabuxx pads to twice the next multiple of four with factors in (2, 3, 5, 7).
_FFT_WIDTH = 5120
_PAIR_BATCH = 650

_mix_log = cp.ElementwiseKernel(
    "raw float32 transmission, raw int32 offsets, raw int32 rows, raw float32 weights, "
    "raw float32 totals, raw float64 fill, int32 width",
    "float32 absorption, float32 derivative",
    """
    const int view = i / width;
    const int column = i % width;
    float sum = 0;
    for (int j = offsets[view]; j < offsets[view + 1]; ++j) {
        const int row = rows[j];
        const int index = row * width + column;
        const double t = fill[row];
        const float value = t < 0 ? transmission[index] :
            float(transmission[index - width] * (1 - t) + transmission[index + width] * t);
        sum += value * weights[j];
    }
    const float value = sum / totals[view];
    const float clipped = value < 1e-6f ? 1e-6f : (value > 10.0f ? 10.0f : value);
    absorption = -logf(clipped);
    derivative = value > 1e-6f && value < 10.0f ? (-1.0f / value) / totals[view] : 0;
    """,
    "roi_mix_log",
    options=("--fmad=false",),
)

_mix_adjoint = cp.ElementwiseKernel(
    "raw float32 cotangent, raw float32 derivative, raw int32 offsets, raw int32 rows, "
    "raw float32 weights, int32 width",
    "float32 transmission",
    """
    const int view = i / width;
    const int column = i % width;
    float sum = 0;
    for (int j = offsets[view]; j < offsets[view + 1]; ++j) {
        const int index = rows[j] * width + column;
        sum += (cotangent[index] * derivative[index]) * weights[j];
    }
    transmission = sum;
    """,
    "roi_mix_adjoint",
)

_apply_weights = cp.ElementwiseKernel(
    "float32 values, raw float32 balanced, raw int32 column_group, "
    "int32 groups, int32 width, int32 start, int32 batch, int32 half",
    "float32 weighted",
    """
    const int local = i / width;
    const int view = start + (local < batch ? local : local - batch + half);
    weighted = values * balanced[view * groups + column_group[i % width]];
    """,
    "roi_ramp_weight",
)


def _csr(rows):
    offsets = np.cumsum([0, *(len(row) for row in rows)], dtype=np.int32)
    indices, weights = zip(*(entry for row in rows for entry in row))
    return cp.asarray(offsets), cp.asarray(indices, dtype=cp.int32), cp.asarray(weights, dtype=cp.float32)


def _angular_grid(degrees, fill):
    n = len(degrees)
    # InterpInfo uses double radians and float32 bin positions.
    turn = 2 * np.pi
    position = (n * (np.mod(degrees * (turn / 360), turn) / turn)).astype("f")
    lower = np.floor(position).astype("i")
    alpha = position - lower.astype("f")

    forward = [[] for _ in degrees]
    transpose = [[] for _ in degrees]
    totals = np.zeros(n, "f")
    for row, (bin0, a) in enumerate(zip(lower, alpha)):
        for destination, weight in ((bin0, np.float32(1) - a), ((bin0 + 1) % n, a)):
            if weight == 0:
                continue
            forward[destination].append((row, weight))
            totals[destination] += weight
            t = fill[row]
            if t < 0:
                transpose[row].append((destination, weight))
            else:
                transpose[row - 1].append((destination, weight * (1 - t)))
                transpose[row + 1].append((destination, weight * t))
    # Both scans have full detector support in every bin, so native edge repair is idle.
    if np.any(totals == 0):
        raise ValueError("The ROI ramp requires a complete angular grid")
    return _csr(forward), _csr(transpose), totals


def _balanced_weights(totals, width, axis):
    # With no lateral shifts in the singleton ETF, weights vary only by angle
    # and by which endpoints of the reflected detector sample are in bounds.
    shift = np.float32(2) * (np.float32(axis) - np.float32((width - 1) / 2))
    s0 = int(np.floor(shift))
    blend = shift - np.float32(s0)
    x = np.arange(width)
    shifted = x[:, None] - np.array([s0, s0 + 1])
    patterns, group = np.unique((shifted >= 0) & (shifted < width), axis=0, return_inverse=True)
    left, right = patterns.T
    reflected = (totals[:, None] * (np.float32(1) - blend)) * left + (totals[:, None] * blend) * right
    total = np.broadcast_to(totals[:, None], reflected.shape).copy()
    n = len(totals)
    step = (2 * np.pi) / n
    angle = step * np.arange(n)
    # Rebalance builds its table on the finite angular interval, including
    # an endpoint at n that uses the last available row.
    for half_turn in (-3, -2, -1, 1, 2, 3):
        position = (angle + half_turn * np.pi) / step
        valid = (position > 1e-12) & (position <= n + 1e-8)
        k0 = np.minimum(np.floor(position[valid]).astype("i"), n - 1)
        k1 = np.minimum(k0 + 1, n - 1)
        alpha = (position[valid] - k0).astype("f")
        alpha[k0 == k1] = 0
        source = reflected if half_turn % 2 else totals[:, None]
        total[valid] += (1 - alpha[:, None]) * source[k0] + alpha[:, None] * source[k1]
    return totals[:, None] / total, group.astype("i")


def _mirror_windows(width, axis):
    axis = np.float32(axis)
    rotation = int(np.floor(float(axis) + 0.5))
    twice = int(np.floor(2 * float(axis) + 0.5))
    radius = min(30, width - 1 - max(rotation, twice - rotation))
    length = twice + 1 - width
    # The scan's offset axis puts the reflected continuation before a
    # constant extension of the direct row's left edge.
    switch = _FFT_WIDTH - (_FFT_WIDTH - width) // 2
    if radius <= 0 or not (switch <= twice + 1 < _FFT_WIDTH):
        raise ValueError("Unsupported detector center for mirrored ROI filtering")
    a = rotation - radius
    b = twice - rotation - radius
    inverse_variance = np.float32(1 / (2 * (radius / 3) ** 2))
    x = np.arange(-radius, radius + 1, dtype="f")
    delta = (x + np.float32(rotation)) - axis
    mirror_delta = (x + np.float32(twice - rotation)) - axis
    wa = np.exp(-(delta**2) * inverse_variance)
    wb = np.exp(-(mirror_delta**2) * inverse_variance)
    return length, slice(a, a + len(wa)), slice(b, b + len(wb)), wa / wa.sum(), wb / wb.sum()


def _ram_lak(n):
    h = np.zeros(_FFT_WIDTH, "f")
    h[0] = 0.25
    odd = np.arange(1, _FFT_WIDTH // 2, 2, dtype="f")
    pi = np.float32(np.pi)
    h[1 : _FFT_WIDTH // 2 : 2] = -1 / (pi * pi * odd * odd)
    h[_FFT_WIDTH // 2 + 1 :] = h[1 : _FFT_WIDTH // 2][::-1]
    return cp.asarray(fft.rfft(h).real * (pi / np.float32(n)))


class Ramp:
    """GPU sinogram stage and transpose of its last forward linearization."""

    def __init__(self, folder, mode, angle_sampling):
        if mode not in (0, 1):
            raise ValueError("Expected parity 0 or 1")
        if angle_sampling not in ("uniformly_rebinned_angles", "individual_exposure_angles"):
            raise ValueError(f"Unknown angular sampling {angle_sampling!r}")
        dest = root / folder
        with np.load(dest / "exposure_geometry.npz") as metadata:
            angles = metadata["angles_deg"][mode:VIEW_COUNT:2]
        n = len(angles)
        self.shape = (n, DETECTOR_WIDTH)
        self.axis = cfg["rotation_center_px"]
        uniform = np.arange(n) * 360.0 / n
        individual = angle_sampling == "individual_exposure_angles"
        self.angles = np.deg2rad(angles if individual else uniform)
        ids = np.load(dest / "withheld_views.npy")
        ids = ids[ids % 2 == mode] // 2
        fill = np.full(n, -1.0)
        fill[ids] = (angles[ids] - angles[ids - 1]) / (angles[ids + 1] - angles[ids - 1])
        self._fill = cp.asarray(fill)
        self._grid, self._grid_transpose, totals = _angular_grid(uniform if individual else angles, fill)
        self._totals = cp.asarray(totals)

        balanced, group = _balanced_weights(totals, DETECTOR_WIDTH, self.axis)
        if individual:
            spacing = np.diff(np.r_[angles[-1] - 360, angles, angles[0] + 360])
            quadrature = (0.5 * (spacing[1:] + spacing[:-1]) * n / 360.0).astype("f")
            balanced *= quadrature[:, None]
        self._balanced = cp.asarray(balanced)
        self._column_group = cp.asarray(group)

        length, self._direct_window, self._opposite_window, wa, wb = _mirror_windows(
            DETECTOR_WIDTH, self.axis
        )
        self._mirror = slice(DETECTOR_WIDTH, DETECTOR_WIDTH + length)
        self._tail = slice(self._mirror.stop, None)
        self._reverse = slice(length - 1, None, -1)
        self._direct_weights = cp.asarray(wa)
        self._opposite_weights = cp.asarray(wb)
        self._response = _ram_lak(n)
        self._derivative = None

    def _input(self, array):
        if array.shape != self.shape:
            raise ValueError(f"Expected sinogram shape {self.shape}")
        return cp.ascontiguousarray(array, dtype=cp.float32)

    def _filter(self, value):
        spectrum = cp.fft.rfft(value, n=_FFT_WIDTH)
        spectrum *= self._response
        return cp.fft.irfft(spectrum, n=_FFT_WIDTH)

    def _weight(self, values, start, stop, out=None):
        args = (
            values,
            self._balanced,
            self._column_group,
            self._balanced.shape[1],
            self.shape[1],
            start,
            stop - start,
            self.shape[0] // 2,
        )
        return _apply_weights(*args) if out is None else _apply_weights(*args, out)

    def _batches(self, values, output):
        half = self.shape[0] // 2
        paired = values.reshape(2, half, self.shape[1])
        result = output.reshape(paired.shape)
        for start in range(0, half, _PAIR_BATCH):
            stop = min(start + _PAIR_BATCH, half)
            yield start, stop, paired[:, start:stop], result[:, start:stop]

    def forward(self, transmission):
        """Fill withheld views, grid transmissions, take -log and filter."""
        transmission = self._input(transmission)
        self._derivative = None
        absorption, derivative = _mix_log(
            transmission,
            *self._grid,
            self._totals,
            self._fill,
            self.shape[1],
            size=transmission.size,
        )
        absorption = absorption.reshape(self.shape)
        output = cp.empty_like(absorption)
        for start, stop, rows, out in self._batches(absorption, output):
            direct = cp.sum(rows[..., self._direct_window] * self._direct_weights, axis=-1)
            opposite = cp.sum(rows[::-1, ..., self._opposite_window] * self._opposite_weights, axis=-1)
            padded = cp.empty((*rows.shape[:-1], _FFT_WIDTH), dtype=cp.float32)
            padded[..., : self.shape[1]] = rows
            padded[..., self._mirror] = rows[::-1, ..., self._reverse] - (opposite - direct)[..., None]
            padded[..., self._tail] = rows[..., :1]
            self._weight(self._filter(padded)[..., : self.shape[1]], start, stop, out)
        self._derivative = derivative
        return output

    def adjoint(self, cotangent):
        """Pull a filtered-sinogram cotangent back to retained transmissions."""
        if self._derivative is None:
            raise RuntimeError("Run forward before requesting its adjoint")
        cotangent = self._input(cotangent)
        output = cp.empty_like(cotangent)
        for start, stop, rows, out in self._batches(cotangent, output):
            padded = self._filter(self._weight(rows, start, stop))
            reflected = padded[..., self._mirror]
            level = cp.sum(reflected, axis=-1)
            out[...] = padded[..., : self.shape[1]]
            out[..., self._reverse] += reflected[::-1]
            out[..., 0] += cp.sum(padded[..., self._tail], axis=-1)
            out[..., self._direct_window] += level[..., None] * self._direct_weights
            out[..., self._opposite_window] -= level[::-1, ..., None] * self._opposite_weights
        return _mix_adjoint(
            output,
            self._derivative,
            *self._grid_transpose,
            self.shape[1],
            size=output.size,
        ).reshape(self.shape)
