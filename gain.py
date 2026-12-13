"""Detector filter response and empirical layer-normal amplitudes on row 124."""

import json
import subprocess
import numpy as np
import metrics
import plot
import reconstruct as r
from matplotlib import pyplot as plt

p = r.root / 'results'
h = r.root / 'held_out'
refits = json.loads((r.root / 'selected.json').read_text())
keys = [r.historical_reconstruction, r.geometry_and_timing_only]
keys += [next(k for k in refits if f'__{m}__' in k) for m in metrics.BACKPROJECTORS]


def label(key):
    mode, method, kernel, _ = key.split('__')
    interpolation = {'keys_cubic': 'Cubic', 'linear': 'Linear', 'lanczos3': 'Lanczos-3'}[kernel]
    angles = 'individual angles' if mode == 'individual_exposure_angles' else 'uniform angles'
    return f'{interpolation} {method.upper()} · {angles}'


f = np.fft.rfftfreq(r.FFT_WIDTH)
# The two 2025 geometries share the phase worker. Probe it with a vertical line.
imp = np.frombuffer(subprocess.check_output(['.build/phase_impulse']), dtype='f')
assert imp.size == r.DETECTOR_WIDTH
old = abs(np.exp(-2j * np.pi * f[:, None] * (np.arange(len(imp)) - r.DETECTOR_WIDTH // 2)) @ imp)
# Sum the vertical weights (fy = 0), then average amplitudes over detector tiles.
bank = r.kernels([refits[k] for k in keys[2:]]).get()
data = np.column_stack([old, old, np.abs(bank.sum(axis=3)).mean(axis=(0, 1))])
g = data / data[0]
names = [
    '2025 HA',
    '2025 HA with geometry and timing corrections',
    *map(label, keys[2:]),
]
np.savetxt(
    p / 'filter_gain.csv',
    np.c_[f, f / 0.00864, g],
    delimiter=',',
    header=','.join(['cycles_per_pixel', 'cycles_per_mm'] + names),
    comments='',
)
rows = metrics.regions('held_out')
anchors = plot.read(h / 'normals.csv')
ims = [np.load(h / 'full' / (k + '.npy'), mmap_mode='r') for k in keys]
power = []
for i, row in enumerate(rows):
    x, y = int(row['x']), int(row['y'])
    images = np.array([z[y : y + 256, x : x + 256] for z in ims])
    _, patches, theta = metrics.spectral_terms(images, metrics.config(anchors, i))
    mask = abs(np.cos(metrics.ANGLE[None] - theta[:, None, None])) >= np.cos(np.pi / 12)
    power.append(
        np.stack(
            [np.mean(abs(patches[:, mask & (metrics.RING == k)]) ** 2, axis=1) for k in range(1, 16)], axis=1
        )
    )
power = np.asarray(power)
q = (np.arange(1, 16) + 0.5) / 32
db = 10 * np.log10(power / power[:, 0:1])
med = np.median(db, axis=0)

np.savetxt(
    p / 'slice_ratio_dB.csv',
    np.c_[q, q / 0.00864, med.T],
    delimiter=',',
    header=','.join(['ring_midpoint_cycles_per_pixel', 'cycles_per_mm'] + names),
    comments='',
)
plt.rcParams.update(
    {
        'svg.hashsalt': 'frequency',
        'svg.fonttype': 'none',
        'font.size': 10,
        'axes.spines.right': False,
        'axes.spines.top': False,
        'axes.spines.left': False,
        'axes.edgecolor': '#cbd5da',
        'text.color': '#122e41',
        'axes.labelcolor': '#405667',
        'xtick.color': '#405667',
        'ytick.color': '#405667',
    }
)
fig, (a, b) = plt.subplots(2, 1, figsize=(11.1, 8.05))
fig.subplots_adjust(left=0.1, right=0.965, top=0.81, bottom=0.136, hspace=0.61)
fig.text(0.037, 0.947, 'Spatial frequency response  /  BM18 HA', size=19, weight='bold')
colors = ['#475569', '#6c59b4', '#007e79', '#c85417']
short = [
    '2025 HA',
    '2025 HA + geometry and timing',
    *map(label, keys[2:]),
]
for i in [0, 2, 3]:
    a.plot(f, g[:, i], color=colors[i], lw=2.4, ls='--' if i == 0 else '-')
a.set_yscale('log')
a.set_ylim(min(0.036, 0.9 * g.min()), max(1.15, 1.1 * g.max()))
a.set_yticks(
    [0.04, 0.06, 0.1, 0.2, 0.4, 0.6, 1], labels=['0.04', '0.06', '0.10', '0.20', '0.40', '0.60', '1.00']
)
a.minorticks_off()
a.set_ylabel('Amplitude gain  (×, log scale)')
a.set_title('A    Projection filters before the log transform', loc='left', size=12, weight='bold', pad=10)
a.text(0.49, 0.76, 'Both 2025 filters coincide', ha='right', color=colors[0], fontsize=10)
for i in range(4):
    b.plot(
        q,
        med[i],
        color=colors[i],
        lw=2,
        ls='--' if i == 0 else '-',
        marker='o' if i else None,
        ms=4,
        label=short[i],
    )
b.set_title(
    'B    Reconstructed amplitude across layers  /  median of 23 compressed regions',
    loc='left',
    size=12,
    weight='bold',
    pad=10,
)
b.set_ylabel('Relative to 2025 HA  (dB)')
b.set_xlabel('Spatial frequency  (cycles / pixel)', labelpad=7)
for ax in (a, b):
    ax.set_xlim(0, 0.5)
    ax.set_xticks(np.arange(0, 0.501, 0.05))
    ax.tick_params(length=0, pad=6)
    ax.grid(color='#e1e9ed', lw=0.8)
    ax.set_axisbelow(True)
    ax.axvspan(0.125, 0.1875, color='#def2e9', zorder=-2)
fig.legend(
    *b.get_legend_handles_labels(),
    loc='upper center',
    bbox_to_anchor=(0.5, 0.922),
    ncol=4,
    frameon=False,
    fontsize=9.6,
    columnspacing=1.6,
)
fig.text(
    0.1,
    0.057,
    'Shaded band = FRC scoring range.   0.10 cycles/pixel = 10 px per cycle = 86.4 µm.   Nyquist = 0.50 cycles/pixel.',
    fontsize=9.5,
)
fig.text(
    0.1,
    0.03,
    'A   Horizontal detector response, normalized at zero frequency.     B   Full-view row 124, local normals ±15°. Includes noise and artifacts.',
    fontsize=9.2,
    color='#405667',
)
fig.savefig(p / 'gain.svg', metadata={'Date': None})

path = p / 'gain.svg'
path.write_text(''.join(line.rstrip() + '\n' for line in path.read_text().splitlines()))
