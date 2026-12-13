"""Fit all seven filter families through the native ROI operators."""

import json
from itertools import product
from time import perf_counter
import measurements as model
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
import metrics
import reconstruct as r

work = r.root
out = work / 'results'
contexts = [
    '__'.join(parts) for parts in product(metrics.ANGLE_MODES, metrics.BACKPROJECTORS, metrics.INTERPOLATORS)
]
families = dict(
    model.FILTER_FAMILIES,
    fit_unsharp_only=[1, 2],
    fit_tikhonov_only=[3, 4, 5],
    fit_tikhonov_unsharp=[1, 2, 3, 4, 5],
)


def starting_points(family):
    starts = [model.START] if family == 'fit_paganin' else [model.START, model.ALT_START]
    if 0 in families[family]:
        near_zero = model.START.copy()
        near_zero[0] = 1.0
        starts.append(near_zero)
    elif family == 'fit_tikhonov_unsharp':
        # The stronger alternative would give negative pre-log transmission at δ/β = 0.
        starts[1] = np.array([0.0, 1.0, 1.2, 0.2, 0.3, 0.2])
    return starts


def data(context):
    return tuple(
        model.group(context + '__published_phase_and_unsharp', split, r.cfg)
        for split in ('train', 'validation')
    )


def solve(value_gradient, batches, family, initial):
    # Keep a fixed shape for the compiled function. Disabled parameters stay constant.
    active = np.array(families[family])
    x = model.encode(np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0]))
    x[active] = model.encode(initial)[active]
    cache = {}
    trajectory = []

    def evaluate(point):
        key = point.tobytes()
        if key not in cache:
            unit = x.copy()
            unit[active] = point
            (loss, valid), gradient = value_gradient(unit, *batches)
            cache[key] = (float(loss), np.asarray(gradient)[active], float(valid), unit)
        return cache[key]

    def train(point):
        value, grad, _, _ = evaluate(point)
        if not np.isfinite(value) or not np.isfinite(grad).all():
            raise FloatingPointError('Non-finite objective or gradient')
        return value, grad

    def save(point):
        assert np.isfinite(evaluate(point)[2]), 'Nonphysical iterate'
        trajectory.append(evaluate(point))

    start = perf_counter()
    save(x[active])
    fit = minimize(
        train,
        x[active],
        jac=True,
        bounds=[(0.0, 1.0)] * len(active),
        method='L-BFGS-B',
        callback=save,
        options=dict(ftol=3.0e-6, gtol=3.0e-6, maxiter=80, maxls=25),
    )
    seconds = perf_counter() - start
    # Compare only accepted iterates, including the initial point.
    step = min(range(len(trajectory)), key=lambda i: trajectory[i][2])
    loss, _, valid, unit = trajectory[step]
    params = dict(zip(model.KEYS, np.asarray(model.decode(unit)).tolist()))
    return dict(
        parameters=params,
        initial_parameters=dict(zip(model.KEYS, np.asarray(model.decode(x)).tolist())),
        training_objective=-loss,
        validation_objective=-valid,
        rejected=sum(not np.isfinite(a[2]) for a in cache.values()),
        step=step,
        iterations=fit.nit,
        evaluations=len(cache),
        success=bool(fit.success),
        status=str(fit.message),
        seconds=seconds,
    )


def train():
    from roi_operator import NativeProjector
    from roi_filter import Filter

    bank = Filter('development')
    report = {}
    for context in contexts:
        batches = data(context)
        operator = NativeProjector(bank, context)
        value_gradient = operator.value_gradient
        jax.block_until_ready(value_gradient(model.encode(model.START), *batches))
        for family in families:
            trials = [solve(value_gradient, batches, family, p) for p in starting_points(family)]
            selected = max(range(len(trials)), key=lambda i: trials[i]['validation_objective'])
            key = context + '__' + family
            report[key] = dict(selected_start=selected, trials=trials)
            print(len(report), key, trials[selected]['validation_objective'], flush=True)
            tmp = work / 'fits.tmp'
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
            tmp.replace(work / 'fits.json')


def check():
    from roi_operator import NativeProjector
    from roi_filter import Filter

    for p in (*model.BOUNDS.T, model.START, model.ALT_START):
        np.testing.assert_allclose(model.decode(model.encode(p)), p, atol=1e-10, rtol=0)
    bank = Filter('development')
    for key in contexts:
        NativeProjector(bank, key).check(data(key))
    verify()


def reference_direction():
    """Independent finite differences through the original full-slice path, not the ROI code."""
    direction = np.random.default_rng(42).standard_normal(6)
    return direction / np.linalg.norm(direction), 0.002


def full_difference_images():
    direction, h = reference_direction()
    x = model.encode(model.START)
    jobs = {}
    for sign, label in [(-1, 'minus'), (1, 'plus')]:
        p = dict(zip(model.KEYS, np.asarray(model.decode(x + sign * h * direction)).tolist()))
        for key in contexts:
            jobs[key + '__' + label] = p
    r.execute('development', jobs)


def verify():

    direction, h = reference_direction()
    records = []
    for context in contexts:
        stats = json.loads((work / (context + '.json')).read_text())
        batch = data(context)[0]

        def full_loss(label):
            images = metrics.crop(work / 'development', context + '__' + label)[:, :6]
            dx = {'check': 0, 'plus': h, 'minus': -h}[label]
            params = model.decode(model.encode(model.START) + dx * direction)
            return float(model.loss(params, batch, jnp.asarray(images)))

        full = (full_loss('plus') - full_loss('minus')) / (2 * h)
        expected = np.dot(stats['gradient'], direction)
        np.testing.assert_allclose(full, expected, rtol=0.02, atol=2e-4)
        np.testing.assert_allclose(full_loss('check'), stats['loss'], rtol=0, atol=2e-5)
        records.append(
            dict(
                **stats,
                parameter_order=model.KEYS,
                physical_start=model.START.tolist(),
                full_slice_direction=direction.tolist(),
                full_slice_step=h,
                full_slice_finite_difference=full,
                gradient_dot_direction=expected,
                full_slice_relative_error=abs(full - expected) / abs(expected),
            )
        )
    out.mkdir(exist_ok=True, parents=True)
    (out / 'gradient_checks.json').write_text(json.dumps(records, indent=2, allow_nan=False) + '\n')
    print('Full-slice directional derivative checks:', [r['full_slice_relative_error'] for r in records])
