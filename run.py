"""Reproduce the two-plane PHerc0306B HA experiment."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--refit',
        action='store_true',
        help='Optimize the filters with 204 L-BFGS-B starts.',
    )
    parser.add_argument(
        'stage', nargs='?', choices=('check', 'train', 'select', 'report'), help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.refit:
        os.environ['NANORECON_WORK'] = 'work/sequences'

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='8', NABUXX_PHASE_LOG='0')
os.environ['LD_LIBRARY_PATH'] = '/usr/local/cuda/lib64:' + os.getenv('LD_LIBRARY_PATH', '')
if Path('/dev/shm').is_dir() and shutil.disk_usage('/dev/shm').free > 16 * 2**30:
    os.environ.setdefault('NANORECON_TMP', '/dev/shm')

import numpy as np
import reconstruct as r
import json
import csv
import optimize as fit
import metrics
import sequences

work, out = fit.work, fit.out
refit = work.name == 'sequences'
unfiltered_ghbp = 'uniformly_rebinned_angles__ghbp__linear__no_phase_retrieval'


def script(*args):
    subprocess.run([sys.executable, '-u', *args], check=True)


def simulation_name(key, multiline=False):
    mode, method, kernel, family = key.split('__')
    angles = {
        'individual_exposure_angles': 'Individual exposure angles',
        'uniformly_rebinned_angles': 'Uniformly rebinned angles',
    }[mode]
    sampling = {'keys_cubic': 'Keys cubic', 'lanczos3': 'Lanczos-3', 'linear': 'Linear'}[kernel]
    filters = {
        'fit_paganin': 'Paganin only',
        'fit_unsharp_only': 'Unsharp only',
        'fit_tikhonov_only': 'Tikhonov only',
        'fit_paganin_unsharp': 'Paganin + unsharp',
        'fit_paganin_tikhonov': 'Paganin + Tikhonov',
        'fit_tikhonov_unsharp': 'Unsharp + Tikhonov',
        'fit_paganin_tikhonov_unsharp': 'Paganin + unsharp + Tikhonov',
        'no_phase_retrieval': 'Reference, Ram-Lak only',
        'published_phase_and_unsharp': '2025 Paganin + unsharp settings',
        'historical_ha_2025': '2025 HA recreation',
        'geometry_and_timing_only': '2025 HA with geometry and timing corrections',
    }[family]
    if multiline:
        return f'{method.upper()} · {sampling}\n{angles}\n{filters}'
    return f'{angles} · {method.upper()} · {sampling} · {filters}'


def save(name, records):
    if 'reconstruction' in records[0]:
        records = [dict(simulation=simulation_name(row['reconstruction']), **row) for row in records]
    out.mkdir(exist_ok=True, parents=True)
    with (out / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def save_png(winners, folder='held_out'):
    from PIL import Image

    for name in winners:
        path = work / folder / 'full' / (name + '.npy')
        im = np.load(path, mmap_mode='r')
        assert im.shape == (4635, 4635) and np.isfinite(im).all()
        Image.fromarray(np.clip(255 * (im + 0.03) / 0.175, 0, 255).astype('uint8')).save(
            path.with_suffix('.png')
        )


def parameters(report=None):
    if report is None:
        with open('config/filters.csv') as stream:
            return {
                row['reconstruction']: {k: float(row[k]) for k in fit.model.KEYS if row[k]}
                for row in csv.DictReader(stream)
            }
    jobs = {}
    for key, entry in report.items():
        p = entry['trials'][entry['selected_start']]['parameters'].copy()
        if not p['unsharp_amount']:
            p['unsharp_sigma_px'] = 0.0
        if not p['blur_sigma_px'] and not p['motion_smear_multiplier']:
            for name in fit.model.KEYS[3:]:
                del p[name]
        jobs[key] = p
    return jobs


def reconstruct_fits(folder, jobs):
    for context in fit.contexts:
        group = {k: p for k, p in jobs.items() if k.startswith(context + '__')}
        assert len(group) == len(fit.families)
        r.execute(folder, group)


def controls():
    return {f'{c}__{name}': p for c in fit.contexts for name, p in r.controls.items()}


def prepare(folder):
    r.prepare(folder)
    for name in (r.historical_reconstruction, r.geometry_and_timing_only):
        if name == r.geometry_and_timing_only:
            r.correct(folder)
        if folder == 'held_out':
            r.execute(folder, {name: r.published_filters})
        r.execute(folder, {name: r.published_filters}, render=True)
        save_png([name], folder)
    jobs = controls()
    if folder == 'development' and refit:
        jobs.update(
            {c + '__check': dict(zip(fit.model.KEYS, fit.model.START.tolist())) for c in fit.contexts}
        )
    r.execute(folder, jobs)
    metrics.create_probes(folder)
    sequences.freeze(work / folder)


def select():
    report = json.loads((work / 'fits.json').read_text()) if refit else None
    candidates = parameters(report)
    assert set(candidates) == {f'{c}__{f}' for c in fit.contexts for f in fit.families}
    jobs = controls() | candidates
    rows = metrics.score_cases('development', list(jobs))
    validation = [row for row in rows if row['split'] == 'validation']
    assert len(validation) == len(jobs)
    references = [row for row in validation if row['reconstruction'] not in candidates]
    save('validation_references.csv', references)
    validation = [row for row in validation if row['reconstruction'] in candidates]
    validation.sort(key=lambda row: -row['passes_high_frequency_guard'])
    selected = {}
    seen = set()
    for rank, row in enumerate(validation, 1):
        key = row['reconstruction']
        context = key.rsplit('__', 1)[0]
        eligible = row['passes_high_frequency_guard']
        row['validation_rank'] = rank if eligible else ''
        row['refit_rank'] = ''
        if eligible and context not in seen:
            selected[key] = jobs[key]
            seen.add(context)
            row['refit_rank'] = len(selected)
    if len(selected) != len(fit.contexts):
        raise ValueError('No eligible fit for one or more reconstruction settings. Check objective.eligible.')

    if refit:
        smooth_score = fit.jax.jit(fit.model.loss)
        batches = {context: fit.data(context)[1] for context in fit.contexts}
    starts = []
    for row in validation:
        key = row['reconstruction']
        row.update({name: jobs[key].get(name, '') for name in fit.model.KEYS})
        row['active_filters'] = (
            ' + '.join(
                name
                for name, active in (
                    ('Paganin', row['paganin_delta_beta'] > 0),
                    ('Unsharp', row['unsharp_amount'] > 0),
                    ('Tikhonov', bool(row['blur_sigma_px'] or row['motion_smear_multiplier'])),
                )
                if active
            )
            or 'Ram-Lak only'
        )
        if not refit:
            continue
        context = key.rsplit('__', 1)[0]
        entry = report[key]
        trials = entry['trials']
        trial = trials[entry['selected_start']]
        params = np.array([trial['parameters'][name] for name in fit.model.KEYS])
        crops = metrics.crop(work / 'development', key)[:, 6:9]
        score = -float(smooth_score(params, batches[context], crops))
        np.testing.assert_allclose(score, trial['validation_objective'], atol=2e-4, rtol=0, err_msg=key)
        row.update(
            starts=len(trials),
            converged_starts=sum(t['success'] for t in trials),
            checkpoint_step=trial['step'],
            roi_objective=trial['validation_objective'],
            full_slice_objective=score,
        )
        row['selected_start_delta_beta'] = trial['initial_parameters']['paganin_delta_beta']
        assert len(trials) == len(fit.starting_points(row['filter_family']))
        for i, t in enumerate(trials):
            starts.append(
                dict(
                    reconstruction=key,
                    selected=i == entry['selected_start'],
                    **{'initial_' + k: v for k, v in t['initial_parameters'].items()},
                    **t['parameters'],
                    validation_objective=t['validation_objective'],
                    training_objective=t['training_objective'],
                    converged=t['success'],
                    status=t['status'],
                    iterations=t['iterations'],
                    checkpoint_step=t['step'],
                )
            )
    if starts:
        save('optimizer_starts.csv', starts)
    save('validation.csv', validation)

    (work / 'selected.json').write_text(json.dumps(selected, indent=2) + '\n')
    print('Locked in validation order', list(selected), flush=True)


def render(folder, selected):
    for i in range(0, len(selected), 8):
        batch = dict(list(selected.items())[i : i + 8])
        r.execute(folder, batch, render=True)
        save_png(batch, folder)


def sequence_tables(folder, scores, methods):
    """Repeat discovery with the two view halves reversed, after model selection."""
    paths, reverse = sequences.load(folder), sequences.find(folder, swap=True)
    regions = metrics.regions('held_out')
    comparison, details = [], []
    for key in methods:
        row = scores[key]
        matches = sequences.measure(folder, key, paths)
        spans = sequences.stack_score(matches)
        other = sequences.stack_score(sequences.measure(folder, key, reverse))
        np.testing.assert_allclose(100 * spans[:, 0].mean(), row['net_sequence_span_pp'])
        comparison.append(
            dict(
                reconstruction=key,
                sequence_joint_score=row['joint_score'],
                sequence_span_pp=row['net_sequence_span_pp'],
                recovered=row['recovered_sequences'],
                total=len(paths),
                reversed_span_pp=100 * other[:, 0].mean(),
                reversed_recovered=int(sum(other[:, 4] >= 7)),
                reversed_total=len(reverse),
                isolated_gap_pp=row['net_gap_recovery_pp'],
                tight_gap_pp=row['tight_gap_recovery_pp'],
                rays=row['mean_withheld_ray_correlation'],
                line=row['line_fourier_correlation'],
                frc=row['perpendicular_frc'],
            )
        )
        counts = {}
        for path, match, span in zip(paths, matches, spans):
            region = regions[path['region']]['region_id']
            counts[region] = counts.get(region, 0) + 1
            details.append(
                dict(
                    reconstruction=key,
                    region=region,
                    sequence=counts[region],
                    discovery='odd' if path['half'] else 'even',
                    section_matches=''.join('Y' if x else '-' for x in match[0]),
                    longest_run=int(span[4]),
                    net_span_pp=100 * span[0],
                )
            )
    save('matched_comparison.csv', comparison)
    save('sequence_details.csv', details)


def report_results():
    import plot

    validation = plot.read(out / 'validation.csv')
    selected = json.loads((work / 'selected.json').read_text())
    folder = work / 'held_out'
    keys = [row['reconstruction'] for row in validation]
    references = [*controls(), r.historical_reconstruction, r.geometry_and_timing_only]
    scores = {r['reconstruction']: r for r in metrics.score_cases('held_out', keys + references)}
    assert len(scores) == len(keys) + len(references)
    save('references.csv', [scores[k] for k in references])
    ranking = []
    for row in validation:
        key = row['reconstruction']
        test = scores[key]
        ranking.append(
            dict(
                rank=row['validation_rank'],
                reconstruction=key,
                validation_score=row['joint_score'],
                held_out_score=test['joint_score'],
                **{
                    field: test[field]
                    for field in (
                        'net_sequence_span_pp',
                        'net_sequence_recovery_pp',
                        'recovered_sequences',
                        'sequences',
                        'net_gap_recovery_pp',
                        'tight_gap_recovery_pp',
                        'mean_withheld_ray_correlation',
                        'line_fourier_correlation',
                        'perpendicular_frc',
                    )
                },
                active_filters=row['active_filters'],
                passes_validation_guard=row['passes_high_frequency_guard'],
                selected_start_delta_beta=row.get('selected_start_delta_beta', ''),
            )
        )
    save('ranking.csv', ranking)
    save('held_out.csv', [scores[k] for k in keys])
    save(
        'full_slices.csv',
        [
            dict(reconstruction=k, filename=k + '.npy', preview=k + '.png')
            for k in [r.historical_reconstruction, r.geometry_and_timing_only, unfiltered_ghbp, *selected]
        ],
    )
    plot.filter_matrix(ranking, out)
    contrasts = [('geometry_and_timing', r.geometry_and_timing_only, r.historical_reconstruction)]
    by_context = {k.rsplit('__', 1)[0]: k for k in selected}
    for context, k in by_context.items():
        contrasts.extend(
            [
                ('vs_2025_ha', k, r.historical_reconstruction),
                ('after_fixes', k, r.geometry_and_timing_only),
                ('vs_ram_lak_only', k, context + '__no_phase_retrieval'),
            ]
        )
        if context.endswith('lanczos3'):
            for other in ('linear', 'keys_cubic'):
                contrasts.append(
                    ('lanczos_vs_' + other, k, by_context[context.removesuffix('lanczos3') + other])
                )
    first = lambda part: next(k for k in selected if part in k)
    ghbp, fbp = first('__ghbp__'), first('__fbp__')
    contrasts.append(('refitted_backprojectors', ghbp, fbp))
    sequence_tables(
        folder, scores, [r.historical_reconstruction, r.geometry_and_timing_only, unfiltered_ghbp, fbp, ghbp]
    )
    groups = [row['group_id'] for row in metrics.regions('held_out')]
    changes = plot.paired_changes(contrasts, scores, groups, folder)
    save(
        'paired_changes.csv',
        [
            dict(
                candidate_name=simulation_name(row['candidate']),
                reference_name=simulation_name(row['reference']),
                **row,
            )
            for row in changes
        ],
    )
    shown = [r.historical_reconstruction] + [
        first(f'__{method}__{kernel}__')
        for method in metrics.BACKPROJECTORS
        for kernel in metrics.INTERPOLATORS
    ]
    labels = ['2025 HA recreation'] + [simulation_name(k, True) for k in shown[1:]]
    rows = [r for k in shown[1:] for r in changes if r['candidate'] == k and r['reference'] == shown[0]]
    plot.figures(shown, labels, folder, out, rows)
    print('Validation winner:', simulation_name(keys[0]), scores[keys[0]]['joint_score'])


def main():
    out.mkdir(exist_ok=True, parents=True)
    prepare('development')
    if refit:
        fit.full_difference_images()
        script('run.py', 'check')
        script('run.py', 'train')
    jobs = parameters(json.loads((work / 'fits.json').read_text()) if refit else None)
    reconstruct_fits('development', jobs)
    script('run.py', 'select')
    selected = json.loads((work / 'selected.json').read_text())
    render('development', selected)
    prepare('held_out')
    assert set(np.load(work / 'development/withheld_views.npy')).isdisjoint(
        np.load(work / 'held_out/withheld_views.npy')
    )
    reconstruct_fits('held_out', jobs)
    render('held_out', selected | {unfiltered_ghbp: r.unfiltered})
    script('run.py', 'report')
    script('gain.py')
    for i in range(130):
        (r.cache / f'{i}.npy').unlink()


if __name__ == '__main__':
    stages = {None: main, 'check': fit.check, 'train': fit.train, 'select': select, 'report': report_results}
    stages[args.stage]()
