"""Plot the held-out comparison after locking the filter choices."""

import csv

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke

import metrics

import objective
from reconstruct import historical_reconstruction as BASE

COLORS = ['#505b68', '#4b6ec2', '#8e4f9d', '#007f75', '#b45325', '#b03a69', '#428631']


def read(path):
    with open(path, newline='') as stream:
        return list(csv.DictReader(stream))


def paired_changes(contrasts, summary, groups, folder):
    # Paired resampling of 13 antipodal blocks and 10 spatial groups.
    rng = np.random.default_rng(744)
    angular = rng.multinomial(13, [1 / 13] * 13, 10000)
    group_ids = sorted(set(groups))
    spatial = rng.multinomial(len(group_ids), [1 / len(group_ids)] * len(group_ids), 10000)
    weights = np.eye(len(group_ids))[[group_ids.index(g) for g in groups]]
    sw = spatial @ weights.T
    cache = {}
    for key in sorted({k for _, a, b in contrasts for k in (a, b)}):
        records = read(folder / 'region_scores' / f'{key}.csv')
        n = lambda field: np.array([float(r[field]) for r in records])
        values = {}
        for name in ('net_gap_recovery_pp', 'tight_gap_recovery_pp'):
            prefix = 'tight_' if name == 'tight_gap_recovery_pp' else ''
            values[name] = (
                100
                * (sw @ (n(prefix + 'matched_count') - n(prefix + 'displaced_count')))
                / (sw @ n(prefix + 'gap_count'))
            )
        for name in ('line_fourier_correlation', 'perpendicular_frc'):
            values[name] = (sw @ n(name)) / sw.sum(1)
        terms = metrics.terms(folder, key, 'held_out')
        assert terms.shape == (3, 260, 8, 129), terms.shape
        a = terms.reshape(3, 2, 13, 10, 8, 129).sum((1, 3, 4))
        c = np.array([angular @ (item @ metrics.masks.T) for item in a])
        rays = c[0] / np.sqrt(c[1] * c[2])
        for i in range(3):
            values[
                (
                    'ray_correlation_0_08_to_0_20',
                    'ray_correlation_0_20_to_0_35',
                    'ray_correlation_0_35_to_0_45',
                )[i]
            ] = rays[:, i]
        values['mean_withheld_ray_correlation'] = rays.mean(1)
        count = sw @ n('sequences')
        values['net_sequence_span_pp'] = (
            100 * (sw @ (n('span_sum') - n('displaced_span_sum'))) / np.maximum(1, count)
        )
        values['net_sequence_recovery_pp'] = (
            100 * (sw @ (n('long_run_count') - n('displaced_long_run_count'))) / np.maximum(1, count)
        )
        values['joint_score'] = objective.score(
            rays.mean(1),
            values['net_sequence_span_pp'] / 100,
            values['line_fourier_correlation'],
            values['perpendicular_frc'],
        )
        cache[key] = values
    rows = []
    for effect, candidate, reference in contrasts:
        for metric in cache[candidate]:
            value = float(summary[candidate][metric])
            baseline = float(summary[reference][metric])
            lo, hi = np.percentile(cache[candidate][metric] - cache[reference][metric], [2.5, 97.5])
            rows.append(
                dict(
                    effect=effect,
                    candidate=candidate,
                    reference=reference,
                    metric=metric,
                    candidate_value=value,
                    reference_value=baseline,
                    change=value - baseline,
                    lower_95=lo,
                    upper_95=hi,
                )
            )
    return rows


def frc(keys, anchors, count, labels, folder, output):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), sharey=True, layout='constrained')
    freq = np.arange(1, 16) / 32
    for k, color, label in zip(keys, COLORS, labels):
        images = np.load(folder / 'crops' / f'{k}.npy', mmap_mode='r')
        curves = np.array([metrics.curves(images[:, i], metrics.config(anchors, i)) for i in range(count)])
        for j, ax in enumerate(axes):
            ax.plot(
                freq + j / 64,
                np.nanmean(curves[:, j], axis=0),
                color=color,
                lw=1.8,
                marker='o',
                ms=2.3,
                label=label,
            )
    lower = min(-0.12, min(ax.dataLim.ymin for ax in axes) - 0.03)
    for ax, title in zip(
        axes, ('Line profiles across layers', 'Fourier ring correlation across layers (±15°)')
    ):
        ax.axvspan(4 / 32, 6 / 32, color='#dbeee7', zorder=-2)
        ax.axvspan(0.224, 0.5, color='#f8e9dc', zorder=-2)
        ax.set(title=title, xlabel='Spatial frequency (cycles / pixel)', xlim=(0, 0.5), ylim=(lower, 1.05))
        ax.axhline(0, color='#c9cdd0', lw=0.7)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Even / odd view correlation')
    fig.legend(
        handles=[Line2D([], [], color=c, lw=2, label=l) for c, l in zip(COLORS, labels)],
        loc='outside upper center',
        ncol=4,
        frameon=False,
    )
    fig.text(
        0.5,
        -0.035,
        'Green marks the scoring band. Sand marks frequencies at risk of angular aliasing near the rim.',
        ha='center',
        fontsize=9,
        color='#505b68',
    )
    fig.savefig(output / 'frc.svg', bbox_inches='tight', metadata={'Date': None})
    plt.close(fig)


def quality(rows, labels, output):
    specs = [
        ('net_sequence_span_pp', 'Net consecutive span · points'),
        ('net_sequence_recovery_pp', 'Seven-section recovery · points'),
        ('joint_score', 'Joint score'),
        ('line_fourier_correlation', 'Line Fourier correlation'),
        ('perpendicular_frc', 'Perpendicular FRC'),
        ('mean_withheld_ray_correlation', 'Mean withheld-ray correlation'),
        ('ray_correlation_0_08_to_0_20', 'Withheld rays · 0.08–0.20 cycles/px'),
        ('ray_correlation_0_20_to_0_35', 'Withheld rays · 0.20–0.35 cycles/px'),
        ('ray_correlation_0_35_to_0_45', 'Withheld rays · 0.35–0.45 cycles/px'),
    ]
    top = len(labels) - 2
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 14), sharey=True, layout='constrained')
    fig.suptitle('Change from the 2025 HA recreation', fontsize=14, weight='bold')
    for ax, (metric, title) in zip(axes.flat, specs):
        selected = [r for r in rows if r['metric'] == metric and r['reference'] == BASE]
        assert len(selected) == len(labels) - 1
        ax.axvline(0, color='#9aa5ac', lw=0.8, ls='--')
        limits = [0]
        for j, (row, color) in enumerate(zip(selected, COLORS[1:])):
            x, lo, hi = (row[n] for n in ('change', 'lower_95', 'upper_95'))
            ax.plot([lo, hi], [top - j, top - j], color=color, lw=2)
            ax.plot(x, top - j, 'o', color=color, ms=4)
            limits.extend([lo, hi])
            ax.annotate(
                f'{x:+.2f}' if metric.endswith('_pp') else f'{x:+.4f}',
                (x, top - j),
                xytext=(0, 7),
                textcoords='offset points',
                ha='center',
                color=color,
                fontsize=8,
            )
        pad = max((max(limits) - min(limits)) * 0.2, 0.0001)
        ax.set_xlim(min(limits) - pad, max(limits) + pad)
        ax.set_ylim(-0.45, top + 0.52)
        ax.set_yticks(range(top, -1, -1), labels[1:])
        ax.set_title(title, loc='left', fontsize=10, weight='bold')
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.tick_params(axis='x', labelsize=8)
        ax.locator_params(axis='x', nbins=4)
    fig.text(
        0.5,
        -0.035,
        'Zero marks the 2025 HA recreation. Bars show paired 95% bootstrap intervals on the held-out slice.',
        ha='center',
        fontsize=9,
        color='#505b68',
    )
    fig.savefig(output / 'quality.svg', bbox_inches='tight', metadata={'Date': None})
    plt.close(fig)


def comparison(keys, regions, anchors, labels, folder, output):
    indices = [
        next(i for i, r in enumerate(regions) if r['region_id'] == name)
        for name in ('challenge-north-01', 'challenge-center-01', 'challenge-south-01')
    ]
    images = [np.load(folder / 'full' / f'{key}.npy', mmap_mode='r') for key in keys]
    fig, axes = plt.subplots(3, len(keys), figsize=(2.88 * len(keys), 8.8), layout='constrained')
    for row, i in enumerate(indices):
        region = regions[i]
        x, y = int(region['x']), int(region['y'])
        points = [p for p in anchors if int(p['index']) == i]
        kept = []
        for p in points:
            center = np.array([float(p['x']), float(p['y'])])
            if (
                np.any(center < 25)
                or np.any(center > 231)
                or any(np.linalg.norm(center - q) < 70 for q, _ in kept)
            ):
                continue
            kept.append((center, float(p['normal_deg'])))
            if len(kept) == 3:
                break
        for col, ax in enumerate(axes[row]):
            ax.imshow(
                images[col][y : y + 256, x : x + 256],
                cmap='gray',
                vmin=-0.03,
                vmax=0.145,
                interpolation='none',
            )
            for center, degrees in kept:
                theta = np.deg2rad(degrees)
                delta = 13 * np.array([np.cos(theta), np.sin(theta)])
                arrow = ax.annotate(
                    '',
                    xy=center + delta,
                    xytext=center - delta,
                    arrowprops=dict(arrowstyle='->', color='#4ff2e1', lw=1.2),
                )
                arrow.arrow_patch.set_path_effects([withStroke(linewidth=2.5, foreground='black')])
            ax.plot(
                [14, 14 + 500 / 8.64],
                [239, 239],
                color='white',
                lw=2,
                path_effects=[withStroke(linewidth=3.5, foreground='black')],
            )
            ax.text(
                14,
                229,
                '500 µm',
                color='white',
                fontsize=7,
                path_effects=[withStroke(linewidth=2, foreground='black')],
            )
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(labels[col], fontsize=8.5, weight='bold')
            if col == 0:
                ax.set_ylabel(
                    region['region_id'].replace('challenge-', '').replace('-01', '').title(), fontsize=10
                )
    fig.text(
        0.5,
        -0.01,
        'Full-view reconstructions · 256 × 256 native pixels · matched window [−0.03, 0.145] · arrows show local normals',
        ha='center',
        fontsize=9,
        color='#505b68',
    )
    fig.savefig(output / 'comparison.svg', bbox_inches='tight', metadata={'Date': None})
    plt.close(fig)


def filter_matrix(ranking, output):
    """Show every new fit, including ineligible scores and collapsed filters."""
    from matplotlib.patches import Rectangle

    families = [
        ('fit_paganin', 'Paganin\nonly'),
        ('fit_unsharp_only', 'Unsharp\nonly'),
        ('fit_tikhonov_only', 'Tikhonov\nonly'),
        ('fit_paganin_unsharp', 'Paganin\n+ unsharp'),
        ('fit_paganin_tikhonov', 'Paganin\n+ Tikhonov'),
        ('fit_tikhonov_unsharp', 'Unsharp\n+ Tikhonov'),
        ('fit_paganin_tikhonov_unsharp', 'Paganin + unsharp\n+ Tikhonov'),
    ]
    table = {row['reconstruction']: row for row in ranking}
    with plt.rc_context({'svg.hashsalt': 'filters', 'svg.fonttype': 'none', 'font.size': 10}):
        fig, ax = plt.subplots(figsize=(13.6, 7.7))
        fig.subplots_adjust(left=0.235, right=0.99, top=0.77, bottom=0.15)
        values = [row['held_out_score'] for row in ranking if int(row['passes_validation_guard'])]
        lo, hi = min(values), max(values)
        labels = []
        for i, mode in enumerate(metrics.ANGLE_MODES):
            for j, method in enumerate(metrics.BACKPROJECTORS):
                for k, kind in enumerate(('linear', 'keys_cubic', 'lanczos3')):
                    y = i * 6 + j * 3 + k
                    labels.append(f'{method.upper()}   ·   {("Linear", "Keys cubic", "Lanczos-3")[k]}')
                    for x, (family, _) in enumerate(families):
                        row = table[f'{mode}__{method}__{kind}__{family}']
                        valid = int(row['passes_validation_guard'])
                        value = row['held_out_score']
                        selected = str(row['rank']) == '1'
                        level = (value - lo) / max(hi - lo, 1e-12)
                        color = plt.cm.BuGn(0.1 + 0.59 * np.clip(level, 0, 1)) if valid else '#ecedef'
                        ax.add_patch(
                            Rectangle(
                                (x - 0.487, y - 0.478),
                                0.974,
                                0.956,
                                facecolor=color,
                                edgecolor='#092b45' if selected else 'white',
                                lw=2 if selected else 0.5,
                            )
                        )
                        suffix = '*' if 'unsharp' in family and 'Unsharp' not in row['active_filters'] else ''
                        ax.text(
                            x,
                            y,
                            f'{value:.5f}{suffix}',
                            ha='center',
                            va='center',
                            weight='bold' if selected else 'normal',
                            color='#656b74' if not valid else 'white' if level > 0.73 else '#112f3d',
                        )
        ax.set(
            xticks=range(7),
            xticklabels=[f[1] for f in families],
            yticks=range(12),
            yticklabels=labels,
            xlim=(-0.5, 6.5),
            ylim=(11.5, -0.5),
        )
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
        for y in (2.5, 5.5, 8.5):
            ax.axhline(y, color='#344658' if y == 5.5 else '#b2bdc7', lw=1, clip_on=False)
        for y, label in ((0.75, 'Uniformly\nrebinned\nangles'), (0.25, 'Individual\nexposure\nangles')):
            fig.text(0.024, 0.15 + 0.62 * y, label, va='center', weight='bold', color='#11384c', fontsize=11)
        fig.text(
            0.024,
            0.934,
            'Held-out joint score by filter combination',
            weight='bold',
            fontsize=17,
            color='#11384c',
        )
        fig.text(
            0.024,
            0.892,
            '84 native fits   /   HA row 124   /   23 compressed regions   /   Higher scores are better',
            color='#425769',
            fontsize=11,
        )
        fig.text(
            0.024,
            0.085,
            'The outline marks the row 74 validation winner. Grey cells failed the validation guard.',
            color='#334456',
        )
        fig.text(
            0.024,
            0.049,
            '* The fit set sharpening to zero. All reconstructions use Ram-Lak. Reference reconstructions are listed separately.',
            color='#334456',
        )
        path = output / 'filter_matrix.svg'
        fig.savefig(path, metadata={'Date': None})
        plt.close(fig)
        path.write_text(''.join(line.rstrip() + '\n' for line in path.read_text().splitlines()))


def figures(keys, labels, folder, output, rows):
    assert len(set(keys)) == len(labels) == len(keys) and len(keys) == 7
    anchors = read(folder / 'normals.csv')
    regions = read('config/compressed_regions.csv')
    plt.rcParams.update(
        {
            'font.size': 9,
            'font.family': 'DejaVu Sans',
            'svg.fonttype': 'none',
            'svg.hashsalt': 'nanorecon',
            'axes.spines.top': False,
            'axes.spines.right': False,
        }
    )
    frc(keys, anchors, len(regions), labels, folder, output)
    quality(rows, labels, output)
    comparison(keys, regions, anchors, labels, folder, output)
    for file in ('frc.svg', 'quality.svg', 'comparison.svg'):
        path = output / file
        path.write_text(''.join(line.rstrip() + '\n' for line in path.read_text().splitlines()))
