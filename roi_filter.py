"""Differentiable, GPU-resident version of the 46-row transmission filter."""

import cupy as cp
from cupy_backends.cuda.libs import cublas
import numpy as np
from scipy import fft

import reconstruct as recon
from reconstruct import DETECTOR_WIDTH, FFT_HEIGHT, FFT_WIDTH, FREQUENCY_COUNT
from reconstruct import STRIP_HEIGHT, TILE_PADDING, TILE_WIDTH

TILE_COUNT = DETECTOR_WIDTH // TILE_WIDTH
FFT_ROWS = (-recon.v) % FFT_HEIGHT
HALF_HEIGHT = FFT_HEIGHT // 2
REFLECT_Y = (-np.arange(FFT_HEIGHT)) % FFT_HEIGHT
GAUSSIAN_OFFSETS = np.arange(-16, 17)
_ONE = np.array(1, dtype="F")
_ZERO = np.array(0, dtype="F")


class _KernelGeometry:
    """Parameter-independent spatial and frequency coordinates for the kernel bank."""

    def __init__(self):
        fy, fx = np.meshgrid(fft.fftfreq(FFT_HEIGHT), fft.rfftfreq(FFT_WIDTH), indexing="ij")
        self.discrete = recon.A * (np.sin(np.pi * fx) ** 2 + np.sin(np.pi * fy) ** 2) / np.pi**2
        self.blur_power = -2 * np.pi**2 * (fx**2 + fy**2)
        self.cos_x = np.cos(2 * np.pi * fx[0, :, None] * GAUSSIAN_OFFSETS)
        self.cos_y = np.cos(2 * np.pi * fy[:, 0, None] * GAUSSIAN_OFFSETS)

        x = (np.arange(TILE_COUNT) * TILE_WIDTH + (TILE_WIDTH - 1) / 2 - 1263.5) * 0.001
        y = (np.array([0, 599.5, 1199]) - 599.5) * 0.001
        a, b, c, d, e, g = recon.field
        sx, sy = a * x + b * y[:, None] + e, c * x + d * y[:, None] + g
        self.smear_axis = sx[..., None, None] * fx + sy[..., None, None] * fy
        self.smear_nyquist = sx[..., None] * fx[0] + sy[..., None] * 0.5


def _average_nyquist(transfer, plus_y):
    transfer[..., HALF_HEIGHT, :] = 0.5 * (transfer[..., HALF_HEIGHT, :] + plus_y)
    transfer[..., -1] = 0.5 * (transfer[..., -1] + transfer[..., REFLECT_Y, -1])


def _sinc_derivative(x):
    """Derivative of np.sinc, including its limit at zero."""
    small = np.abs(x) < 1e-3
    derivative = np.empty_like(x)
    np.divide(np.cos(np.pi * x) - np.sinc(x), x, out=derivative, where=~small)
    z = x[small]
    derivative[small] = z * (-(np.pi**2) / 3 + np.pi**4 / 30 * z**2)
    return derivative


class _KernelBank:
    def __init__(self, geometry, params):
        delta_beta, amount, sigma, epsilon, blur, motion = params
        self.geometry = geometry
        self.params = params
        self.phase = 1 / (1 + delta_beta * geometry.discrete)

        if sigma > 0:
            weights = np.exp(-0.5 * (GAUSSIAN_OFFSETS / sigma) ** 2)
            self.weights = weights / weights.sum()
        else:
            self.weights = (GAUSSIAN_OFFSETS == 0).astype(float)
        self.gaussian_x = geometry.cos_x @ self.weights
        self.gaussian_y = geometry.cos_y @ self.weights
        self.unsharp_shape = 1 - self.gaussian_y[:, None] * self.gaussian_x
        self.unsharp = 1 + max(amount, 0) * self.unsharp_shape

        self.blur = np.exp(geometry.blur_power * blur**2)
        self.motion = np.sinc(motion * geometry.smear_axis)
        _average_nyquist(self.motion, np.sinc(motion * geometry.smear_nyquist))
        self.psf = self.blur * self.motion
        self.denominator = self.psf**2 + epsilon
        self.deconvolution = (1 + epsilon) * self.psf / self.denominator
        transfer = self.phase * self.unsharp * self.deconvolution

        filt = fft.ifft(transfer, axis=-2)[..., FFT_ROWS, :]
        self.dc = filt[..., :, 0].sum(axis=-1, keepdims=True)[..., None]
        self.normalized = filt / self.dc
        self.coefficients = np.ascontiguousarray(self.normalized.transpose(1, 3, 2, 0), dtype='F')

    def adjoint(self, cotangent):
        """Pull back Re(sum(cotangent * coefficients)) to the physical parameters."""
        g = self.geometry
        _, amount, sigma, epsilon, blur, motion = self.params
        cotangent = cotangent.transpose(3, 0, 2, 1).astype('D')

        # Undo per-tile DC normalization and the selected rows of the inverse FFT.
        filt_cotangent = cotangent / self.dc
        filt_cotangent[..., 0] -= (filt_cotangent * self.normalized).sum(axis=(-2, -1))[..., None]
        padded = np.zeros(self.psf.shape, 'D')
        padded[..., FFT_ROWS, :] = filt_cotangent
        transfer_cotangent = fft.ifft(padded, axis=-2).real

        phase_cotangent = (transfer_cotangent * self.deconvolution).sum(axis=(0, 1))
        deconvolution_cotangent = transfer_cotangent * (self.phase * self.unsharp)
        psf_squared = self.psf**2
        den_squared = self.denominator**2
        psf_cotangent = deconvolution_cotangent * ((1 + epsilon) * (epsilon - psf_squared) / den_squared)
        motion_derivative = g.smear_axis * _sinc_derivative(motion * g.smear_axis)
        nyquist_derivative = g.smear_nyquist * _sinc_derivative(motion * g.smear_nyquist)
        _average_nyquist(motion_derivative, nyquist_derivative)

        sigma_derivative = 0.0
        if amount > 0 and sigma > 0:
            offsets_squared = GAUSSIAN_OFFSETS**2
            weights_derivative = self.weights * (offsets_squared - self.weights @ offsets_squared) / sigma**3
            shape_derivative = -(g.cos_y @ weights_derivative)[:, None] * self.gaussian_x - self.gaussian_y[
                :, None
            ] * (g.cos_x @ weights_derivative)
            sigma_derivative = np.sum(phase_cotangent * self.phase * amount * shape_derivative)

        return np.array(
            [
                np.sum(phase_cotangent * self.unsharp * -g.discrete * self.phase**2),
                np.sum(phase_cotangent * self.phase * self.unsharp_shape) if amount >= 0 else 0.0,
                sigma_derivative,
                np.sum(deconvolution_cotangent * self.psf * (psf_squared - 1) / den_squared),
                np.sum(psf_cotangent * (2 * blur * g.blur_power * self.psf)),
                np.sum(psf_cotangent * self.blur * motion_derivative),
            ]
        )


_blend = cp.ElementwiseKernel(
    'complex64 lower, complex64 middle, complex64 upper, float32 low, float32 high',
    'complex64 combined',
    'combined = middle + (low * (lower - middle) + high * (upper - middle));',
    'roi_filter_blend',
)


class Filter:
    """Filter corrected transmissions and pull back a detector-row cotangent."""

    def __init__(self, folder):
        with np.load(recon.root / folder / 'exposure_geometry.npz') as geometry:
            rows = geometry['corrected_rows']
        self._geometry = _KernelGeometry()
        self._bank = None
        self._rows = len(rows)
        height = cp.asarray(rows / 599.5, dtype='f')
        self._low = cp.maximum(1 - height, 0)
        self._high = cp.maximum(height - 1, 0)
        self._mix = cp.stack((self._low, 1 - self._low - self._high, self._high), axis=-1)
        self._seam = 0.5 - 0.5 * cp.cos(cp.linspace(0, cp.pi, 64, dtype='f'))
        self._rfft_scale = cp.full(FREQUENCY_COUNT, 2 / FFT_WIDTH, dtype='f')
        self._rfft_scale[[0, FREQUENCY_COUNT - 1]] = 1 / FFT_WIDTH
        self._spectra = cp.empty((TILE_COUNT, FREQUENCY_COUNT, self._rows, STRIP_HEIGHT), dtype='F')
        index = recon.make_index()
        for views, strips in recon.corrected_strips():
            frames = cp.asarray(strips)[:, :, index].transpose(2, 0, 1, 3)
            self._spectra[:, :, views, :] = cp.fft.rfft(frames, axis=-1).transpose(0, 3, 1, 2)

    def forward(self, params):
        self._bank = _KernelBank(self._geometry, np.asarray(params, dtype=float))
        parts = cp.matmul(self._spectra, cp.asarray(self._bank.coefficients))
        combined = _blend(parts[..., 0], parts[..., 1], parts[..., 2], self._low, self._high)
        del parts
        tiles = cp.fft.irfft(combined.transpose(0, 2, 1), n=FFT_WIDTH)
        center = slice(TILE_PADDING, TILE_PADDING + TILE_WIDTH)
        result = tiles[..., center].transpose(1, 0, 2).reshape(self._rows, DETECTOR_WIDTH)
        for right in range(1, TILE_COUNT):
            seam = slice(right * TILE_WIDTH - 32, right * TILE_WIDTH + 32)
            left_pixels = slice(TILE_PADDING + TILE_WIDTH - 32, TILE_PADDING + TILE_WIDTH + 32)
            right_pixels = slice(TILE_PADDING - 32, TILE_PADDING + 32)
            result[:, seam] = (1 - self._seam) * tiles[right - 1, :, left_pixels] + self._seam * tiles[
                right, :, right_pixels
            ]
        return result

    def adjoint(self, cotangent):
        if self._bank is None:
            raise RuntimeError('Filter.adjoint requires a preceding call to forward')

        tiles = cp.zeros((TILE_COUNT, self._rows, FFT_WIDTH), dtype='f')
        center = slice(TILE_PADDING, TILE_PADDING + TILE_WIDTH)
        tiles[..., center] = cotangent.reshape(self._rows, TILE_COUNT, TILE_WIDTH).transpose(1, 0, 2)
        for right in range(1, TILE_COUNT):
            seam = slice(right * TILE_WIDTH - 32, right * TILE_WIDTH + 32)
            left_pixels = slice(TILE_PADDING + TILE_WIDTH - 32, TILE_PADDING + TILE_WIDTH + 32)
            right_pixels = slice(TILE_PADDING - 32, TILE_PADDING + 32)
            tiles[right - 1, :, left_pixels] = (1 - self._seam) * cotangent[:, seam]
            tiles[right, :, right_pixels] = self._seam * cotangent[:, seam]

        spectrum = cp.fft.rfft(tiles).transpose(0, 2, 1)
        del tiles
        spectrum.imag *= -1
        frequency_mix = self._rfft_scale[:, None, None] * self._mix
        weighted = spectrum[..., None] * frequency_mix
        del spectrum
        coefficient_cotangent = self._coefficient_adjoint(weighted)
        return self._bank.adjoint(coefficient_cotangent.get())

    def _coefficient_adjoint(self, weighted):
        # Compute spectra.T @ weighted without materializing the batched
        # transpose. cuBLAS reads each row-major array as its column-major transpose.
        result = cp.empty((TILE_COUNT, FREQUENCY_COUNT, STRIP_HEIGHT, 3), dtype='F')
        handle = cp.cuda.device.get_cublas_handle()
        cublas.setStream(handle, cp.cuda.get_current_stream().ptr)
        cublas.cgemmStridedBatched(
            handle,
            cublas.CUBLAS_OP_N,
            cublas.CUBLAS_OP_T,
            3,
            STRIP_HEIGHT,
            self._rows,
            _ONE.ctypes.data,
            weighted.data.ptr,
            3,
            self._rows * 3,
            self._spectra.data.ptr,
            STRIP_HEIGHT,
            self._rows * STRIP_HEIGHT,
            _ZERO.ctypes.data,
            result.data.ptr,
            3,
            STRIP_HEIGHT * 3,
            TILE_COUNT * FREQUENCY_COUNT,
        )
        return result
