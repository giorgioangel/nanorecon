"""Fixed ridge, gap and withheld-ray metrics for development and held-out evaluation."""

import objective
import sequences
import csv
from multiprocessing import Pool
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter

from probes import extract, hits, perpendicular, refine, register, table, take, vector

WORK = Path(os.environ.get('NANORECON_WORK', 'work/sequence_replay'))
CONFIG = Path('config')
ANGLE_MODES = ('uniformly_rebinned_angles', 'individual_exposure_angles')
BACKPROJECTORS = ('fbp', 'ghbp')
INTERPOLATORS = ('linear', 'keys_cubic', 'lanczos3')
N = 256

freq = fft.rfftfreq(256)
bands = [(0.08, 0.2), (0.2, 0.35), (0.35, 0.45)]
masks = np.array([(freq >= low) & (freq < high) for low, high in bands])

WINDOW = np.hanning(32)
WINDOW_2D = np.outer(WINDOW, WINDOW)
FY, FX = np.meshgrid(fft.fftfreq(32), fft.fftfreq(32), indexing='ij')
RING = np.floor(np.hypot(FX, FY) * 32).astype(int)
ANGLE = np.arctan2(FY, FX)
REGION_FIELDS = (
    'reconstruction,region_index,region,group,normal_count,line_fourier_correlation,perpendicular_frc,scoring_band_rms,diagnostic_high_frequency_line_correlation,diagnostic_high_frequency_perpendicular_frc,high_frequency_rms,'
    'gap_count,matched_count,displaced_count,tight_gap_count,tight_matched_count,tight_displaced_count,even_dx,even_dy,odd_dx,odd_dy'
).split(',')


REGION_FIELDS += [
    'sequences',
    'span_sum',
    'displaced_span_sum',
    'long_run_count',
    'displaced_long_run_count',
]


def region_rows():
    with (CONFIG / 'compressed_regions.csv').open() as stream:
        return list(csv.DictReader(stream))


def regions(folder):
    return [r for r in region_rows() if folder == 'held_out' or r['split'] in ('train', 'validation')]


def ray_spectrum(images):
    patches = images[:, 320:2368].reshape(len(images), 8, 256).astype('d')
    u = np.linspace(-1, 1, 256)
    patches -= patches.mean(2, keepdims=True)
    patches -= (patches @ u)[:, :, None] * u / np.sum(u * u)
    return fft.rfft(patches * np.hanning(256))


def terms(folder, key, split):
    folder = Path(folder)
    original = np.load(folder / 'withheld_log_transmission.npy')
    predicted = np.load(folder / 'ray_predictions' / f'{key}.npy')
    selection = {'train': slice(0, None, 2), 'validation': slice(1, None, 2), 'held_out': slice(None)}[split]
    a, b = [ray_spectrum(images[selection]) for images in (original, predicted)]
    assert a.shape == b.shape
    return np.stack([(a * b.conj()).real, abs(a) ** 2, abs(b) ** 2])


def corr(terms):
    cross, a, b = terms.sum((1, 2))
    return (masks @ cross) / np.sqrt((masks @ a) * (masks @ b))


def config(anchors, i):
    found = [row for row in anchors if int(row['index']) == i]
    centers = np.array([[float(row['x']), float(row['y'])] for row in found])
    theta = np.deg2rad([float(row['normal_deg']) for row in found])
    normal = vector(theta)
    lines = (
        centers[:, None, None]
        + normal[:, None, None] * (np.arange(32) - 15.5)[None, None, :, None]
        + perpendicular(normal)[:, None, None] * np.arange(-2, 3)[None, :, None, None]
    )
    return np.rint(centers).astype(int), lines, theta


def spectral_terms(images, cfg):
    centers, lines, theta = cfg
    profiles = np.stack([take(image, lines, 3) for image in images])
    line = fft.rfft(WINDOW * (profiles - np.average(profiles, axis=3, weights=WINDOW)[..., None]))
    patches = np.stack([images[:, y - 16 : y + 16, x - 16 : x + 16] for x, y in centers], 1)
    center = (patches * WINDOW_2D).sum((2, 3), keepdims=True) / WINDOW_2D.sum()
    patch = fft.fft2(WINDOW_2D * (patches - center))
    return line, patch, theta


def correlation(a, b, pool):
    cross, energy_a, energy_b = [pool(v) for v in [(a * b.conj()).real, abs(a) ** 2, abs(b) ** 2]]
    denom = np.sqrt(energy_a * energy_b)
    value = np.divide(cross, denom, out=np.full_like(cross, np.nan), where=denom > 0)
    return value, np.sqrt(np.mean((energy_a + energy_b) * 0.5))


def sector(patches, theta, low, high):
    band = (RING >= low) & (RING < high)
    selected = abs(np.cos(ANGLE[band] - theta[:, None])) >= np.cos(np.pi / 12)
    bins = np.where(selected, RING[band][None] - low, high - low).ravel()
    return correlation(
        *patches[:, :, band],
        lambda v: np.bincount(bins, weights=v.ravel(), minlength=high - low + 1)[: high - low],
    )


def curves(images, cfg):
    """Return line and normal-sector correlations in frequency bins 1 through 15."""
    lines, patches, theta = spectral_terms(images, cfg)
    line, _ = correlation(*lines[..., 1:16], lambda v: v.sum((0, 1)))
    normal, _ = sector(patches, theta, 1, 16)
    return line, normal


def spectra(images, cfg):
    lines, patches, theta = spectral_terms(images, cfg)
    result = []
    for low, high, line_low, line_high in [(4, 6, 4, 6), (11, 14, 12, 15)]:
        normal, rms = sector(patches, theta, low, high)
        line, _ = correlation(*lines[..., line_low:line_high], lambda v: v.sum((0, 1)))
        result.extend([line.mean(), normal.mean(), rms])
    return result


def crop(folder, key):
    return np.load(folder / 'crops' / f'{key}.npy', mmap_mode='r')


def create_probes(folder):
    rows = regions(folder)
    dest = WORK / folder
    sources = [
        f'{angle_sampling}__{context}__published_phase_and_unsharp'
        for angle_sampling in ANGLE_MODES
        for context in ('fbp__linear', 'fbp__keys_cubic', 'ghbp__linear')
    ]
    reference = np.mean([crop(dest, key)[:, : len(rows)] for key in sources], axis=0)
    assert reference.shape == (2, len(rows), N, N)
    normals, gaps = [], [[], []]
    for i, row in enumerate(rows):
        anchors = list(extract(reference[:, i]))
        normals.extend([row['region_id'], i, *anchor] for anchor in anchors)
        counts = []
        for h in range(2):
            points = list(refine(reference[h, i]))
            gaps[h].extend([i, *point] for point in points)
            counts.append(len(points))
        print(row['region_id'], len(anchors), *counts, flush=True)
    np.save(dest / 'probe_reference.npy', reference)
    table(
        dest / 'normals.csv',
        (
            'region_id,index,x,y,normal_deg,half_disagreement_deg,rms_even_px,rms_odd_px,'
            'even_support,odd_support,seed_deg,score'
        ).split(','),
        normals,
    )
    for h in range(2):
        table(
            dest / f'gaps{h}.csv',
            'index,distance,x0,y0,x1,y1,x2,y2,tx,ty,flank_angle_diff,adjustment_deg'.split(','),
            gaps[h],
        )


def score_case(folder, key, rows, reference, configs, points):
    path = folder / 'region_scores' / f'{key}.csv'
    data = crop(folder, key)
    entries = []
    paths = sequences.load(folder)
    for i, cfg in enumerate(configs):
        together, offsets = [], []
        counts_seq = np.zeros(5)
        for h in range(2):
            pts = points[h][points[h][:, 0] == i]
            shift = register(reference[h, i], data[h, i])
            offsets.extend(shift)
            stack = [d for d in paths if d['region'] == i and d['half'] == h]
            if stack:
                m, _ = sequences.assess(data[1 - h, i], stack, shift)
                span = sequences.stack_score(m)
                runs = sequences.longest(m) >= 7
                counts_seq += [
                    len(stack),
                    span[:, 2].sum(),
                    span[:, 3].sum(),
                    runs[:, 0].sum(),
                    runs[:, 1:].mean(1).sum(),
                ]
            result = hits(gaussian_filter(data[1 - h, i], 0.45), pts, shift)
            together.append(np.c_[pts[:, 1], result])
        values = np.vstack(together)
        counts = []
        for subset in (values[:, 0] > 0, values[:, 0] <= 4):
            v = values[subset]
            counts.extend([len(v), v[:, 2].sum(), v[:, 3].sum()])
        entries.append(
            [
                key,
                i,
                rows[i]['region_id'],
                rows[i]['group_id'],
                len(cfg[0]),
                *spectra(data[:, i], cfg),
                *counts,
                *offsets,
                *counts_seq,
            ]
        )
    temporary = path.with_suffix('.tmp')
    table(temporary, REGION_FIELDS, entries)
    temporary.replace(path)


def aggregate(folder, key, split, selection):
    region_scores = np.genfromtxt(
        folder / 'region_scores' / f'{key}.csv', delimiter=',', names=True, dtype=None, encoding='utf8'
    )[selection]

    def average(name):
        return float(region_scores[name].mean())

    def total(name):
        return float(region_scores[name].sum())

    ray = corr(terms(folder, key, split))
    assert np.isfinite(ray).all()
    n = total('gap_count')
    match, displaced = total('matched_count') / n, total('displaced_count') / n
    line, normal = average('line_fourier_correlation'), average('perpendicular_frc')
    count = total('sequences')
    assert count > 0
    recovery = (total('span_sum') - total('displaced_span_sum')) / count
    extra = dict(
        sequences=int(count),
        regions_with_sequences=int((region_scores['sequences'] > 0).sum()),
        net_sequence_span_pp=100 * recovery,
        mean_span_pct=100 * total('span_sum') / count,
        displaced_span_pct=100 * total('displaced_span_sum') / count,
        recovered_sequences=int(total('long_run_count')),
        net_sequence_recovery_pp=100 * (total('long_run_count') - total('displaced_long_run_count')) / count,
    )
    score = objective.score(ray.mean(), recovery, line, normal)
    angle_sampling, method, interpolation, filter_family = key.split('__', 3)
    tight = total('tight_gap_count')
    tight_net = (
        100 * (total('tight_matched_count') - total('tight_displaced_count')) / tight if tight else np.nan
    )
    return dict(
        reconstruction=key,
        angle_sampling=angle_sampling,
        backprojector=method,
        interpolation=interpolation,
        filter_family=filter_family,
        split=split,
        regions=len(region_scores),
        gap_count=int(n),
        tight_gap_count=int(tight),
        line_fourier_correlation=line,
        perpendicular_frc=normal,
        net_gap_recovery_pp=100 * (match - displaced),
        gap_matches_pct=100 * match,
        displaced_matches_pct=100 * displaced,
        tight_gap_recovery_pp=tight_net,
        ray_correlation_0_08_to_0_20=ray[0],
        ray_correlation_0_20_to_0_35=ray[1],
        ray_correlation_0_35_to_0_45=ray[2],
        mean_withheld_ray_correlation=ray.mean(),
        diagnostic_high_frequency_line_correlation=average('diagnostic_high_frequency_line_correlation'),
        diagnostic_high_frequency_perpendicular_frc=average('diagnostic_high_frequency_perpendicular_frc'),
        high_frequency_rms=average('high_frequency_rms'),
        joint_score=score,
        **extra,
    )


def report(folder, keys, rows):
    path = WORK / folder
    subsets = (
        {'held_out': np.arange(len(rows))}
        if folder == 'held_out'
        else {
            split: [i for i, roi in enumerate(rows) if roi['split'] == split]
            for split in ('train', 'validation')
        }
    )
    result = []
    for subset, selection in subsets.items():
        region_scores = {key: aggregate(path, key, subset, selection) for key in keys}
        for row in region_scores.values():
            reference = region_scores[
                f'{row["angle_sampling"]}__{row["backprojector"]}__{row["interpolation"]}__published_phase_and_unsharp'
            ]
            row['high_frequency_rms_ratio'] = row['high_frequency_rms'] / reference['high_frequency_rms']
            row['passes_high_frequency_guard'] = int(objective.eligible(row['high_frequency_rms_ratio']))
            assert np.isfinite(row['joint_score'])
        result.extend(region_scores.values())
    result.sort(key=lambda row: row['joint_score'], reverse=True)
    summary = path / 'summary.csv'
    temporary = summary.with_suffix('.tmp')
    with temporary.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    temporary.replace(summary)
    return result


def score_cases(folder, keys):
    path = WORK / folder
    rows = regions(folder)
    found = {f.stem for f in (path / 'crops').glob('*.npy')}
    missing = set(keys) - found
    if missing:
        raise FileNotFoundError(f'Missing crops in {path}: {", ".join(sorted(missing))}')
    missing = [key for key in keys if not (path / 'ray_predictions' / f'{key}.npy').is_file()]
    if missing:
        raise FileNotFoundError(f'Missing predictions in {path}: {", ".join(missing)}')
    (path / 'region_scores').mkdir(exist_ok=True)
    reference = np.load(path / 'probe_reference.npy')
    with (path / 'normals.csv').open() as stream:
        anchors = list(csv.DictReader(stream))
    configs = [config(anchors, i) for i in range(len(rows))]
    point_files = [path / f'gaps{h}.csv' for h in range(2)]
    points = [np.loadtxt(file, delimiter=',', skiprows=1)[:, :10] for file in point_files]
    probe_time = max(
        file.stat().st_mtime_ns for file in [path / 'probe_reference.npy', path / 'normals.csv', *point_files]
    )
    tasks = []
    for key in keys:
        dest = path / 'region_scores' / f'{key}.csv'
        crop_time = (path / 'crops' / f'{key}.npy').stat().st_mtime_ns
        if not dest.is_file() or dest.stat().st_mtime_ns < max(probe_time, crop_time):
            tasks.append((path, key, rows, reference, configs, points))
    if tasks:
        with Pool(3) as pool:
            pool.starmap(score_case, tasks)
    print(f'Measured {len(keys)} cases', flush=True)
    return report(folder, keys, rows)
