"""Differentiable measurements on native split-view reconstructions."""

import objective
import csv
import os
from typing import NamedTuple

os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import jax
import jax.numpy as jnp
import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter1d

import metrics
from probes import register

jax.config.update('jax_enable_x64', True)

DEVELOPMENT = metrics.WORK / 'development'

KEYS = [
    'paganin_delta_beta',
    'unsharp_amount',
    'unsharp_sigma_px',
    'tikhonov_epsilon',
    'blur_sigma_px',
    'motion_smear_multiplier',
]
BOUNDS = np.array([[0, 10000.0], [0, 40.0], [0.1, 2.0], [0.001, 1.0], [0, 2.0], [0, 2.0]])


def decode(unit):
    # Log scaling improves conditioning at weak phase retrieval and small epsilon.
    return jnp.stack(
        [
            50 * jnp.expm1(unit[0] * np.log1p(BOUNDS[0, 1] / 50)),
            BOUNDS[1, 1] * unit[1],
            0.1 + 1.9 * unit[2],
            jnp.exp((1 - unit[3]) * np.log(0.001)),
            2 * unit[4],
            2 * unit[5],
        ]
    )


def encode(params):
    x = (params - BOUNDS[:, 0]) / np.ptp(BOUNDS, axis=1)
    x[0] = np.log1p(params[0] / 50) / np.log1p(BOUNDS[0, 1] / 50)
    x[3] = 1 - np.log(params[3]) / np.log(0.001)
    return x


PUBLISHED_FILTERS = np.array([1000.0, 4.0, 1.2, 1.0, 0.0, 0.0])
FILTER_FAMILIES = {
    'fit_paganin': [0],
    'fit_paganin_unsharp': [0, 1, 2],
    'fit_paganin_tikhonov': [0, 3, 4, 5],
    'fit_paganin_tikhonov_unsharp': list(range(6)),
}
START = np.array([1000.0, 4.0, 1.2, 0.08, 0.55, 0.8])
ALT_START = np.array([1400.0, 8.0, 0.85, 0.02, 0.9, 0.45])
N = metrics.N
PAD = 32
F = N + 2 * PAD
FY, FX = np.meshgrid(fft.fftfreq(F), fft.rfftfreq(F), indexing='ij')
A = np.pi * (1.239842e-3 / 116) * 1.1919883738942316e6 / 8.64**2
OFF = np.arange(-12, 13)
BLUR_1D = fft.fft(gaussian_filter1d(np.eye(1, F)[0], 0.85, mode='wrap')).real
BLUR = BLUR_1D[:, None] * BLUR_1D[None, : FX.shape[1]]
TANGENT = gaussian_filter1d(np.eye(31), 2.4, axis=1)[:, 7:-7:2]
SPLINE = 36 / ((4 + 2 * np.cos(2 * np.pi * FX)) * (4 + 2 * np.cos(2 * np.pi * FY)))
W = metrics.WINDOW
WW = metrics.WINDOW_2D
BAND = (metrics.RING >= 4) & (metrics.RING <= 5)
THETA = metrics.ANGLE[BAND]


class Batch(NamedTuple):
    patch_index: np.ndarray
    line_index: np.ndarray
    line_weight: np.ndarray
    line_crop: np.ndarray
    sector: np.ndarray
    index: np.ndarray
    weight: np.ndarray
    centers: np.ndarray
    floor: np.ndarray
    rays: np.ndarray
    field: np.ndarray


def normal_sites(regions):
    with (DEVELOPMENT / 'normals.csv').open() as stream:
        traces = [t for t in csv.DictReader(stream) if int(t['index']) in regions]
    xy = np.array([[float(t['x']), float(t['y'])] for t in traces])
    theta = np.deg2rad([float(t['normal_deg']) for t in traces])
    crop = np.array([list(regions).index(int(t['index'])) for t in traces], 'i')
    normal = np.stack((np.cos(theta), np.sin(theta)), axis=-1)[:, None, None]
    lines = xy[:, None, None] + normal * (np.arange(32) - 15.5)[None, None, :, None]
    lines = lines + normal[..., ::-1] * [1, -1] * np.arange(-2, 3)[None, :, None, None]
    # Cubic B-spline at the same five parallel lines used in the native score.
    base = np.floor(lines).astype('i')
    dx, dy = np.moveaxis((lines - base)[..., None], -2, 0)

    def cubic(t):
        return (
            np.concatenate(
                ((1 - t) ** 3, 4 - 6 * t * t + 3 * t**3, 1 + 3 * t + 3 * t * t - 3 * t**3, t**3), -1
            )
            / 6
        )

    weight = (cubic(dy)[..., None] * cubic(dx)[..., None, :]).reshape(*dx.shape[:-1], 16)

    def offset(k):
        return ((k[:, None] * N + k).ravel()).astype('i')

    line = ((crop[:, None, None] * N + base[..., 1]) * N + base[..., 0])[..., None] + offset(np.arange(-1, 3))
    assert np.min(base) >= 1 and np.max(base) < N - 2
    x, y = np.rint(xy).astype('i').T
    patch = ((crop * N + y) * N + x)[:, None] + offset(np.arange(-16, 16))
    sector = np.abs(np.cos(THETA - theta[:, None])) >= np.cos(np.pi / 12)
    indices = np.where(sector, 2 * crop[:, None] + (metrics.RING[BAND] - 4), 2 * len(regions))
    return patch.reshape(-1, 32, 32), line, weight, crop, indices.astype('i')


def sampling(paths, regions, reference, data):
    """Sample each opposite half on the fixed, registered discovery grid."""
    from sequences import U, S, perpendicular

    paths = [p for p in paths if p['region'] in regions]
    origins = []
    targets = []
    shifts = {}
    for p in paths:
        h = int(p['half'])
        k = int(p['region'])
        i = list(regions).index(k)
        if (h, k) not in shifts:
            shifts[h, k] = register(reference[h, k], data[h, i])
        origins.append(p['origin'] + shifts[h, k])
        targets.append((1 - h) * len(regions) + i)
    n = np.stack([p['normal'] for p in paths])
    centers = np.asarray(origins)[:, None] + n[:, None] * np.array([0, -23, 23])[None, :, None]
    along = np.arange(S[0] - 7, S[-1] + 8)
    xy = (
        centers[:, :, None, None]
        + perpendicular(n)[:, None, None, None] * along[:, None, None]
        + n[:, None, None, None] * U[:, None]
    )
    base = np.floor(xy).astype('i')

    def cubic(t):
        return (
            np.stack(((1 - t) ** 3, 4 - 6 * t * t + 3 * t**3, 1 + 3 * t + 3 * t * t - 3 * t**3, t**3), -1) / 6
        )

    dx, dy = np.moveaxis(xy - base, -1, 0)
    weights = cubic(dx)[..., None, :] * cubic(dy)[..., :, None]
    x, y = np.moveaxis(base[..., None] + np.arange(-1, 3, dtype='i'), -2, 0)
    ids = (
        np.array(targets, dtype='i')[:, None, None, None, None, None] * N + y.clip(0, N - 1)[..., None]
    ) * N + x.clip(0, N - 1)[..., None, :]
    return ids, weights, np.stack([p['pred'] for p in paths])


def expected_span(prob):
    """Expected longest contiguous run in edges, using independent soft section matches."""
    # For each run length k subtract probability of its first occurrence ending at i.
    prob = jnp.asarray(prob)
    n = prob.shape[-1]
    starts = jnp.arange(n)
    sizes = jnp.arange(2, n + 1)

    def step(state, i):
        start = i + 1 - sizes
        run = jnp.prod(
            jnp.where((starts >= start[:, None]) & (starts <= i), prob[..., None, :], 1.0), axis=-1
        )
        prev = state[..., sizes - 2, jnp.maximum(start - 1, 0)]
        first = run * jnp.where(start > 0, prev * (1 - prob[..., start - 1]), 1.0)
        return state.at[..., i + 1].set(state[..., i] - jnp.where(start >= 0, first, 0.0)), None

    init = jnp.ones((*prob.shape[:-1], n - 1, n + 1))
    state, _ = jax.lax.scan(step, init, starts)
    return 1 - state[..., -1].mean(-1)


def sequence_span(coeff, batch):
    """Soft seven-extremum and ordered-polarity tests, then contiguous span less controls."""
    from sequences import SIGN

    a = (coeff.ravel()[batch.index] * batch.weight).sum((-1, -2))
    p = jnp.einsum('bcij,ik->bckj', a, TANGENT)
    d = jnp.diff(p, axis=-1)
    temp = 0.08 * jnp.sqrt(jnp.mean(d * d, axis=-1, keepdims=True) + 1e-18)
    up = jax.nn.sigmoid(d / temp)
    peaks = up[..., :-1] * (1 - up[..., 1:])
    dips = (1 - up[..., :-1]) * up[..., 1:]
    loc = batch.centers[:, None]
    center = jnp.rint(loc).astype('i')
    bins = center[..., None] + jnp.arange(-2, 3)

    def gather(a):
        return jnp.take_along_axis(a[..., None, :], bins - 1, axis=-1)

    prob = jnp.where(jnp.asarray(SIGN[:, None]) > 0, gather(peaks), gather(dips))
    prob = jnp.where(jnp.abs(bins - loc[..., None]) <= 2.000001, prob, 0.0)
    found = 1 - jnp.prod(1 - prob, axis=-1)
    values = jnp.take_along_axis(p, center, axis=-1)
    polarity = jax.nn.sigmoid(-jnp.asarray(SIGN[:-1]) * jnp.diff(values, axis=-1) / temp)
    # Opposite extrema cannot intervene between the seven expected neighborhoods.
    x = jnp.arange(1, p.shape[-1] - 1)
    inside = (x > loc[..., 0:1]) & (x < loc[..., -1:])
    extra = inside & (jnp.min(jnp.abs(x - loc[..., None]), axis=-2) > 2.0)
    clean = jnp.prod(jnp.where(extra, 1 - peaks - dips, 1.0), axis=-1)
    prob = found.prod(-1) * polarity.prod(-1) * clean
    span = expected_span(prob)
    return (span[:, 0] - 0.5 * (span[:, 1] + span[:, 2])).mean()


def group(context, split, scan):
    regions = {i: row for i, row in enumerate(metrics.region_rows()) if row['split'] == split}
    assert len(regions) == {'train': 6, 'validation': 3}[split]
    data = metrics.crop(DEVELOPMENT, context)[:, list(regions)]
    field = np.asarray(scan['smear_coefficients'])
    import sequences

    reference = np.load(DEVELOPMENT / 'probe_reference.npy', mmap_mode='r')
    index, weight, centers = sampling(sequences.load(DEVELOPMENT), regions, reference, data)
    padded = np.pad(data.astype('d'), ((0, 0), (0, 0), (PAD, PAD), (PAD, PAD)), mode='symmetric')
    spectrum = fft.rfft2(padded)
    normal = normal_sites(regions)
    rays = metrics.terms(DEVELOPMENT, context, split).sum(1)
    batch = Batch(*normal, index, weight, centers, None, rays, field)
    batch = jax.device_put(batch)
    spline = fft.irfft2(spectrum * SPLINE)[..., PAD : PAD + N, PAD : PAD + N]
    _, energy = spectra(data.astype('d'), spline, batch)
    return batch._replace(floor=0.25 * energy)


def powers(a, b, pool):
    cross = pool((a * b.conj()).real).reshape(-1)
    e1 = pool((a * a.conj()).real).reshape(-1)
    e2 = pool((b * b.conj()).real).reshape(-1)
    return cross, jnp.stack([e1, e2])


@jax.jit
def spectra(images, spline, batch):
    n = images.shape[1]
    profiles = (spline.reshape(2, -1)[:, batch.line_index] * batch.line_weight).sum(-1)
    centered = profiles - (profiles * W).sum(-1, keepdims=True) / W.sum()
    a, b = jnp.fft.rfft(centered * W)[..., 4:6]

    def pool(z):
        return jax.ops.segment_sum(z.sum(axis=1), batch.line_crop, num_segments=n)

    line = powers(a, b, pool)
    patches = images.reshape(2, -1)[:, batch.patch_index]
    patches -= (patches * WW).sum((-2, -1), keepdims=True) / WW.sum()
    z = jnp.fft.fft2(patches * WW)[:, :, BAND]
    a, b = z.reshape(2, -1)
    normal = powers(a, b, lambda z: jax.ops.segment_sum(z, batch.sector.ravel(), num_segments=2 * n))
    return tuple(jnp.stack([x, y]) for x, y in zip(line, normal))


def ray_score(parameters, batch):
    # Reweight the fixed predicted projection spectrum in eight column windows.
    f = jnp.asarray(metrics.freq)

    def gain(p):
        sigma = jnp.where(p[2] > 0, p[2], 1.2)
        kernel = jnp.exp(-0.5 * (OFF / sigma) ** 2)
        g = jnp.cos(2 * jnp.pi * f[:, None] * OFF) @ (kernel / kernel.sum())
        base = (1 + p[1] * (1 - g)) / (1 + p[0] * A * (jnp.sin(jnp.pi * f) / jnp.pi) ** 2)
        sx = (320 + 128 + 256 * jnp.arange(8) - 1263.5) * 0.001 * batch.field[0] + batch.field[4]
        h = jnp.exp(-2 * jnp.pi**2 * f**2 * p[4] ** 2) * jnp.sinc(p[5] * f * sx[:, None])
        return base * (1 + p[3]) * h / (h**2 + p[3])

    weight = gain(parameters) / gain(PUBLISHED_FILTERS)
    cross, target, predicted = batch.rays

    def pool(v):
        return jnp.asarray(metrics.masks, dtype='float64') @ v.sum(0)

    return (pool(cross * weight) / jnp.sqrt(pool(target) * pool(predicted * weight**2))).mean()


def loss(parameters, batch, native_images):
    padded = jnp.pad(
        native_images.astype(jnp.float64), ((0, 0), (0, 0), (PAD, PAD), (PAD, PAD)), mode='symmetric'
    )
    spectrum = jnp.fft.rfft2(padded)

    def image(kernel):
        return jnp.fft.irfft2(spectrum * kernel)[..., PAD : PAD + N, PAD : PAD + N]

    cross, energy = spectra(image(1.0), image(SPLINE), batch)

    def frc(power):
        return (cross / jnp.sqrt(power[:, 0] * power[:, 1])).mean(-1)

    # Suppressed band energy can make window leakage look like agreement.
    guarded = frc((energy**4 + batch.floor**4) ** 0.25)
    span = sequence_span(image(BLUR * SPLINE), batch)
    return objective.loss(ray_score(parameters, batch), span, guarded[0], guarded[1])
