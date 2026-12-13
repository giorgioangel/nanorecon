"""Discover common ridge normals and cross-parity gap locations."""

import csv

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
from scipy.signal import find_peaks


def table(path, header, rows):
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


def take(image, xy, order=1):
    return map_coordinates(image, [xy[..., 1], xy[..., 0]], order=order, mode='nearest')


def vector(angle):
    return np.stack((np.cos(angle), np.sin(angle)), axis=-1)


def perpendicular(normal):
    return normal[..., ::-1] * [1, -1]


def angle_difference(a, b):
    return np.abs(np.rad2deg(np.angle(np.exp(2j * (a - b)))) * .5)


def tensor(image, sigma=1.05, rho=4):
    gx = gaussian_filter(image, sigma, order=(0, 1))
    gy = gaussian_filter(image, sigma, order=(1, 0))
    u = (gx + 1j * gy)**2
    u /= np.sqrt(1e-6 + abs(u))
    return gaussian_filter(u, rho) / (gaussian_filter(abs(u), rho) + 1e-10)


def trace(image, xy, normal, length=7, radius=3, threshold=.0035):
    """Follow the nearest ridge peak along adjacent sections, then refit it."""
    along = np.arange(-length, length + 1, dtype=float)
    across = np.arange(-2 * radius, 2 * radius + 1) * .5
    basis = np.stack((along * 0 + 1, along, along**2), axis=1)
    grid = (xy[:, None, None]
            + along[None, :, None, None] * perpendicular(normal)[:, None, None]
            + across[None, None, :, None] * normal[:, None, None])
    profile = take(image, grid, 3)
    peak = ((profile[:, :, 1:-1] >= profile[:, :, :-2])
            & (profile[:, :, 1:-1] > profile[:, :, 2:]))
    index = np.argmin(np.where(peak, abs(across[1:-1]), 100.), axis=-1) + 1

    def value(offset):
        return np.take_along_axis(profile, (index + offset)[..., None], axis=-1)[..., 0]

    subpixel = np.clip((value(-1) - value(1))
                       / (2 * np.minimum(value(-1) + value(1) - 2 * value(0), -1e-9)), -.5, .5)
    delta = across[index] + .5 * subpixel
    steps = np.arange(len(across))
    base = np.maximum(np.where(steps < index[..., None], profile, np.inf).min(2),
                      np.where(steps > index[..., None], profile, np.inf).min(2))
    weight = peak.any(2) & (value(0) - base > threshold)

    def fit(w):
        matrix = basis.T[None] @ (w[:, :, None] * basis)
        rhs = (w * delta) @ basis
        return np.linalg.solve(matrix + 1e-8 * np.eye(3), rhs[:, :, None])[..., 0]

    p = fit(weight)
    good = weight & (abs(delta - p @ basis.T) < .8)
    p = fit(good)
    support = good.sum(1)
    rms = np.sqrt((((delta - p @ basis.T) * good)**2).sum(1) / support.clip(1))
    ok = ((support >= np.ceil(.72 * len(along))) & good[:, :3].any(1) & good[:, -3:].any(1)
          & (rms < .42) & (abs(p[:, 2]) * 2 * length < .38)
          & (abs(p[:, 0]) < 1.3) & (abs(p[:, 1]) < .52))
    adjusted = normal - p[:, 1:2] * perpendicular(normal)
    angle = np.arctan2(adjusted[:, 1], adjusted[:, 0])
    return ok, p, rms, angle, support


def extract(images):
    """Keep ridge normals only where the two discovery halves agree."""
    mean = images.mean(0)
    init = tensor(mean)
    wide = tensor(mean, 1.5, 9)
    smoothed = gaussian_filter(mean, .95)
    y, x = np.mgrid[18:238:2, 18:238:2].reshape(2, -1)
    xy = np.stack([x, y], axis=-1)
    angle = .5 * np.angle(init[y, x])
    normal = vector(angle)
    profiles = take(smoothed, xy[:, None] + np.arange(-3, 4)[None, :, None] * normal[:, None])
    mask = ((profiles[:, 2:5].max(1) > np.maximum(profiles[:, :2].min(1), profiles[:, -2:].min(1)) + .006)
            & (smoothed[y, x] > .022) & (smoothed[y, x] < .115))
    mask &= ((abs(init[y, x]) > .35) & (abs(wide[y, x]) > .17)
             & (angle_difference(angle, .5 * np.angle(wide[y, x])) < 20))
    xy, normal, angle = xy[mask], normal[mask], angle[mask]
    (ok, p, rms, a, support), (ok1, p1, rms1, b, support1) = [
        trace(gaussian_filter(half, .9), xy, normal) for half in images
    ]
    disagreement = angle_difference(a, b)
    keep = (ok & ok1 & (disagreement < 7) & (abs(p[:, 0] - p1[:, 0]) < .6)
            & (angle_difference(a, angle) < 17) & (angle_difference(b, angle) < 17))
    phi = np.angle(np.exp(2j * a) + np.exp(2j * b)) * .5
    xy = xy + .5 * (p[:, :1] + p1[:, :1]) * normal
    score = (support + support1) / 30 - (rms + rms1) * .4 + abs(take(init, xy)) * .33
    centers = []
    for j in np.argsort(-score):
        if keep[j] and all(np.sum((xy[j] - v)**2) >= 13**2 for v in centers):
            centers.append(xy[j])
            yield (*xy[j], np.rad2deg(phi[j]), disagreement[j], rms[j], rms1[j],
                   support[j], support1[j], np.rad2deg(angle[j]), score[j])


def refine(image, max_prominence=.012):
    """Follow both flanks of each candidate gap using the discovery half."""
    direction = tensor(image, .8, 2.5)
    y, x = np.mgrid[40:216:5, 40:216:5].reshape(2, -1)
    keep = abs(direction[y, x]) > .35
    xy = np.stack([x[keep], y[keep]], axis=1)
    normal = vector(.5 * np.angle(direction[y[keep], x[keep]]))
    smoothed = gaussian_filter(image, .45)

    def triplets(centers, normals, max_offset):
        offsets = np.arange(-9, 9.1, .5)
        grid = (centers[:, None, None] + offsets[None, :, None, None] * normals[:, None, None]
                + np.arange(-3, 4)[None, None, :, None] * perpendicular(normals)[:, None, None])
        for i, profile in enumerate(take(smoothed, grid).mean(2)):
            peaks = find_peaks(profile, prominence=.002, distance=4)[0]
            options = []
            for left, right in zip(peaks[:-1], peaks[1:]):
                middle = left + np.argmin(profile[left:right + 1])
                if (abs(offsets[middle]) <= max_offset and 2.5 <= offsets[right] - offsets[left] <= 6
                        and min(middle - left, right - middle) >= 2
                        and .002 <= min(profile[left], profile[right]) - profile[middle] < max_prominence):
                    options.append((abs(offsets[middle]), left, middle, right))
            if options:
                _, left, middle, right = min(options)
                yield i, grid[i, [left, middle, right], 3]

    candidates = list(triplets(xy, normal, 2.5))
    if not candidates:
        return
    points = np.stack([p for _, p in candidates])
    normal = normal[[i for i, _ in candidates]]
    (ok, _, rms, a, count), (ok1, _, rms1, b, count1) = [
        trace(gaussian_filter(image, .6), points[:, flank], normal, length=4, radius=2, threshold=.001)
        for flank in (0, 2)
    ]
    phi = np.angle(np.exp(2j * a) + np.exp(2j * b)) * .5
    new = vector(phi)
    new *= np.sign((new * normal).sum(1))[:, None]
    disagreement = angle_difference(a, b)
    adjustment = angle_difference(phi, np.arctan2(normal[:, 1], normal[:, 0]))
    kept = np.flatnonzero(ok & ok1 & (disagreement <= 15) & (adjustment <= 20))
    refined = []
    for k, pts in triplets(points[kept, 1], new[kept], 1.):
        i = kept[k]
        if np.max(np.linalg.norm(pts - points[i], axis=1)) <= 1.5:
            quality = (count[i] + count1[i]) - (rms[i] + rms1[i]) * 3 - disagreement[i] * .05
            refined.append((quality, pts, new[i], disagreement[i], adjustment[i]))
    found = []
    for _, pts, unit, delta, adj in sorted(refined, key=lambda row: -row[0]):
        if all(np.linalg.norm(pts[1] - p) >= 5 for p in found):
            found.append(pts[1])
            yield [round(2 * np.linalg.norm(pts[0] - pts[2])) * .5,
                   *pts.ravel(), *perpendicular(unit), delta, adj]


def register(reference, image):
    """Estimate the low-frequency subpixel translation in the discovery half."""
    reference = gaussian_filter(reference, 1.35) - gaussian_filter(reference, 4)
    image = gaussian_filter(image, 1.35) - gaussian_filter(image, 4)
    y, x = np.mgrid[8:248:2, 8:248:2]
    base = reference[y, x].astype(np.float64).ravel()
    base -= base.mean()
    base /= np.linalg.norm(base)

    def cost(params):
        dx, dy = params
        predicted = map_coordinates(image, [y + dy, x + dx], order=1).astype(float).ravel()
        predicted -= predicted.mean()
        return -np.dot(base, predicted) / np.linalg.norm(predicted)

    result = minimize(cost, [0., 0.], method='Powell', bounds=[(-2, 2)] * 2,
                      options={'xtol': 1e-3, 'ftol': 1e-6})
    return result.x


def hits(image, points, shift=(0, 0)):
    """Apply the same ordered extrema criteria at each site and displaced control."""
    tangent = points[:, 8:]
    normal = tangent[:, ::-1] * [-1, 1]
    positions = points[:, 2:8].reshape(-1, 3, 2)
    loc = np.rint(((positions - positions[:, 1:2]) * normal[:, None]).sum(2) * 2).astype(int) + 12
    offsets = np.arange(-6, 6.01, .5) + np.array([0, -23, 23])[:, None]
    xy = (positions[:, 1, None, None, None, :] + shift
          + normal[:, None, None, None, :] * offsets[None, :, :, None, None]
          + tangent[:, None, None, None, :] * np.arange(-3, 4)[None, None, None, :, None])
    profiles = map_coordinates(image, [xy[..., 1], xy[..., 0]], order=1).mean(-1)
    values = np.take_along_axis(profiles, loc[:, None], axis=-1)
    polarity = values[..., 1] < np.minimum(values[..., 0], values[..., 2])
    a, b, c = profiles[..., :-2], profiles[..., 1:-1], profiles[..., 2:]
    maxima = (b > a) & (b >= c)
    minima = (b < a) & (b <= c)
    where = np.arange(1, 24)
    left = maxima & (abs(where - loc[:, None, 0:1]) <= 2)
    right = maxima & (abs(where - loc[:, None, 2:3]) <= 2)
    strict = np.zeros_like(polarity)
    for k in range(10, 15):
        strict |= minima[..., k - 1] & (left & (where < k)).any(-1) & (right & (where > k)).any(-1)
    success = polarity & strict
    return np.column_stack((polarity[:, 0], success[:, 0], success[:, 1:].mean(-1)))
