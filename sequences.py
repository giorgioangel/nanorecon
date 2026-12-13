"""Cross-fit local stacks of four consecutive ridges in saved HA split images."""

import csv
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from probes import tensor, perpendicular, vector, take

# Nine sections across 16 pixels of layer length. Half-pixel transverse sampling.
S = np.arange(-8, 9, 2)
U = np.arange(-23, 23.01, 0.5)
MID = len(U) // 2
BASIS = np.stack((np.ones_like(S), S, S**2), axis=-1)
SIGN = np.array([1, -1, 1, -1, 1, -1, 1])


def profiles(image, origins, normals):
    """Sample tangentially smoothed profiles in a local normal/tangent frame."""
    s = np.arange(S[0] - 7, S[-1] + 8)
    grid = (
        origins[:, None, None, :]
        + normals[:, None, None, :] * U[None, :, None]
        + perpendicular(normals)[:, None, None, :] * s[:, None, None]
    )
    a = take(gaussian_filter(image, 0.85), grid, 3)
    return gaussian_filter1d(a, 2.4, axis=1)[:, 7:-7:2, :]


def extrema(a):
    prev, mid, following = a[..., :-2], a[..., 1:-1], a[..., 2:]
    found = np.zeros_like(a, dtype='i1')
    found[..., 1:-1] = ((mid > prev) & (mid >= following)).astype('i1') - ((mid < prev) & (mid <= following))
    return found


def seeds(profiles):
    """Consecutive maxima and minima in the central section, with no skipped peaks."""
    a = profiles[:, len(S) // 2]
    rid, col = np.nonzero(extrema(a))
    if len(col) < 7:
        return np.empty(0, int), np.empty((0, 7), int)
    windows = np.lib.stride_tricks.sliding_window_view(col, 7)
    keep = (rid[:-6] == rid[6:]) & (abs(windows[:, 3] - MID) <= 8)
    rid, windows = rid[:-6][keep], windows[keep]
    good = geometry(a[rid[:, None], windows], windows)
    return rid[good], windows[good]


def geometry(v, k):
    spacing = np.diff(k[..., ::2], axis=-1)
    return (
        (spacing.min(-1) >= 6)
        & (spacing.max(-1) <= 28)
        & (spacing.max(-1) <= 2.5 * spacing.min(-1))
        & (np.diff(k, axis=-1).min(-1) >= 2)
        & ((-SIGN[:-1] * np.diff(v, axis=-1)).min(-1) >= 0.002)
        & (v.min(-1) > 0.015)
        & (v.max(-1) < 0.135)
    )


def match(a, expected, tolerance, discovery=False):
    """Each predicted extremum needs its own ordered match, with no extras between."""
    kind = extrema(a)
    k = np.rint(expected).astype(int)
    offsets = np.arange(-tolerance, tolerance + 1)
    nearby = np.clip(k[..., None] + offsets, 1, len(U) - 2)
    loc = np.arange(len(a))[:, None, None]
    dist = np.where(kind[loc, nearby] == SIGN[:, None], abs(nearby - expected[..., None]), 100.0)
    best = np.take_along_axis(nearby, dist.argmin(-1)[..., None], axis=-1)[..., 0]
    row = loc[:, :, 0]
    number = np.cumsum(abs(kind), axis=1)
    ordered = (np.diff(number[row, best], axis=1) == 1).all(1)
    valid = (dist.min(-1).max(-1) <= tolerance + 1.0e-6) & ordered
    if discovery:
        valid &= np.diff(best, axis=-1).min(-1) >= 2
    else:
        v = a[row, np.clip(k, 0, len(U) - 1)]
        valid &= (-SIGN[:-1] * np.diff(v, axis=-1) > 0).all(1)
    return valid, best


def longest(mask):
    run = np.zeros(mask.shape[:-1], dtype=int)
    best = run.copy()
    for col in np.moveaxis(mask, -1, 0):
        run = (run + 1) * col
        best = np.maximum(best, run)
    return best


def discover(image, region, half, swap=False):
    y, x = np.mgrid[36:221:3, 36:221:3].reshape(2, -1)
    # Assign the discovery split before looking at the data. Each stack stays in one quadrant.
    subset = (x // 128 + y // 128 + region + swap) % 2 == half
    y, x = y[subset], x[subset]
    local = tensor(image, 1.1, 7)[y, x]
    ii = abs(local) > 0.28
    origins = np.stack((x, y), 1)[ii]
    normals = vector(0.5 * np.angle(local[ii]))
    a = profiles(image, origins, normals)
    rid, center = seeds(a)
    if not len(rid):
        return []
    p = a[rid]
    origin, n = origins[rid], normals[rid]
    k = np.zeros((len(p), len(S), 7))
    ok = np.zeros((len(p), len(S)), bool)
    mid = len(S) // 2
    k[:, mid] = center
    ok[:, mid] = True
    for direction in [-1, 1]:
        for j in range(1, mid + 1):
            t = mid + j * direction
            prev = k[:, t - direction]
            valid, idx = match(p[:, t], prev, 3, True)
            k[:, t] = np.where(valid[:, None], idx, prev)
            ok[:, t] = valid
    # Fit seven independent smooth paths, using only observed, supported sections.
    w = ok.astype(float)
    coef = np.linalg.solve(
        BASIS.T @ (w[..., None] * BASIS) + np.eye(3) * 1.0e-8, BASIS.T @ (k * w[..., None])
    )
    pred = BASIS @ coef
    err = abs(k - pred) * 0.5
    support = match(p.reshape(-1, len(U)), pred.reshape(-1, 7), 2)[0].reshape(len(p), len(S))
    slope = 0.5 * (coef[:, 1, None, :] + 2 * S[None, :, None] * coef[:, 2, None, :])
    space = np.diff(pred[:, :, ::2], axis=2) * 0.5
    good = (
        (longest(support) >= 7)
        & (abs(slope).max((1, 2)) <= 0.7)
        & (np.ptp(slope, axis=2).max(1) <= 0.65)
        & (space.min((1, 2)) >= 2.75)
        & (space.max((1, 2)) <= 14.5)
        & (np.diff(pred, axis=2).min((1, 2)) >= 1.5)
        & (pred.min((1, 2)) >= 4)
        & (pred.max((1, 2)) <= len(U) - 5)
    )
    quality = support.sum(1) - (err * support[..., None]).sum((1, 2)) / (7 * support.sum(1).clip(1))
    found = {}
    for i in np.argsort(-quality):
        if not good[i]:
            continue
        x, y = origin[i]
        tile = (int(y // 128), int(x // 128))
        if any(np.linalg.norm(d['origin'] - origin[i]) < 36 for d in found.values()):
            continue
        xy = coordinates(origin[i], n[i], pred[i])
        if (xy[:, :, 0] // 128 != tile[1]).any() or (xy[:, :, 1] // 128 != tile[0]).any():
            continue
        # Both displaced controls, registration and smoothing must stay on the detector crop.
        if (np.minimum(xy, 255 - xy) < (23 * abs(n[i]) + 8 * abs(perpendicular(n[i])) + 5)).any():
            continue
        found[i] = dict(
            region=region,
            half=half,
            tile=tile,
            origin=origin[i],
            normal=n[i],
            pred=pred[i],
            support=support[i],
            quality=quality[i],
        )
    return list(found.values())


def coordinates(origin, normal, pred):
    return origin + perpendicular(normal) * S[:, None, None] + normal * (pred - MID)[..., None] * 0.5


def assess(data, paths, shifts, tolerance=2):
    """Fixed predicted tracks, evaluated on the opposite split and ±23 px controls."""
    origins = np.stack([d['origin'] for d in paths]) + np.array(shifts)
    normals = np.stack([d['normal'] for d in paths])
    pred = np.stack([d['pred'] for d in paths])
    centers = origins[:, None] + normals[:, None] * np.array([0, -23, 23])[None, :, None]
    p = profiles(data, centers.reshape(-1, 2), normals.repeat(3, axis=0))
    matches, found = match(p.reshape(-1, len(U)), pred.repeat(3, axis=0).reshape(-1, 7), tolerance)
    return matches.reshape(len(paths), 3, len(S)), found.reshape(len(paths), 3, len(S), 7)


def stack_score(matches):
    """Net share of 16 px spanned by the longest contiguous run of complete profiles."""
    lengths = longest(matches)
    span = (lengths - 1).clip(0) / (len(S) - 1)

    def net(v):
        return v[:, 0] - v[:, 1:].mean(1)

    return np.column_stack(
        (net(span), net(1.0 * (lengths >= 7)), span[:, 0], span[:, 1:].mean(1), lengths[:, 0])
    )


def measure(folder, key, paths):
    data = np.load(folder / 'crops' / (key + '.npy'), mmap_mode='r')
    with (folder / 'region_scores' / (key + '.csv')).open() as f:
        rows = list(csv.DictReader(f))
    out = np.empty((len(paths), 3, len(S)), bool)
    for i, half in sorted({(d['region'], d['half']) for d in paths}):
        ix = [j for j, d in enumerate(paths) if d['region'] == i and d['half'] == half]
        parity = 'odd' if half else 'even'
        shift = [float(rows[i][parity + '_d' + c]) for c in 'xy']
        out[ix] = assess(data[1 - half, i], [paths[j] for j in ix], shift)[0]
    return out


def find(folder, swap=False):
    ref = np.load(folder / 'probe_reference.npy', mmap_mode='r')
    return [d for i in range(ref.shape[1]) for h in (0, 1) for d in discover(ref[h, i], i, h, swap)]


def freeze(folder):
    paths = find(folder)
    np.savez(folder / 'sequences.npz', **{k: np.stack([p[k] for p in paths]) for k in paths[0]})
    print(folder, len(paths), 'sequences', flush=True)


def load(folder):
    with np.load(folder / 'sequences.npz') as z:
        a = dict(z)
    return [{k: v[i] for k, v in a.items()} for i in range(len(a['half']))]
