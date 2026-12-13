"""First-order JAX operator for the full transmission-to-ROI path at fixed geometry."""

from threading import RLock
import json

import cupy as cp
import jax
import jax.numpy as jnp
import numpy as np

import measurements as model
import metrics
from roi_bp import Backprojector
from roi_ramp import Ramp


class NativeProjector:
    """JAX receives nine paired crops. The 13,000-view intermediates stay on the GPU."""

    def __init__(self, bank, context):
        self.context = context
        sampling, method, kernel = context.split('__')
        if method == 'ghbp':
            from roi_ghbp import HierarchicalBackprojector as operator
        elif method == 'fbp':
            operator = Backprojector
        else:
            raise ValueError(method)
        regions = metrics.regions('development')
        assert [r['split'] for r in regions] == ['train'] * 6 + ['validation'] * 3
        origins = [(int(r['x']), int(r['y'])) for r in regions]
        self.bank = bank
        self.ramps = [Ramp('development', h, sampling) for h in (0, 1)]
        self.bp = [operator(ramp.angles, ramp.axis, origins, kernel) for ramp in self.ramps]
        self.lock = bank.roi_lock = getattr(bank, 'roi_lock', RLock())
        self.last = None
        image_spec = jax.ShapeDtypeStruct((2, len(origins), 256, 256), jnp.float32)
        valid_spec = jax.ShapeDtypeStruct((), jnp.bool_)
        param_spec = jax.ShapeDtypeStruct((6,), jnp.float64)

        def primal(params):
            return jax.pure_callback(self.forward, (image_spec, valid_spec), params)

        @jax.custom_vjp
        def render(params):
            return primal(params)

        def backward(params, cotangent):
            return (jax.pure_callback(self.adjoint, param_spec, params, cotangent[0]),)

        render.defvjp(lambda p: (primal(p), p), backward)
        self.render = render  # physical parameters -> (paired native crops, feasible)

        def objective(unit, train, validation):
            params = model.decode(unit)
            images, valid = render(params)

            def score(crops, batch):
                return model.loss(params, batch, crops)

            # The physical domain excludes a nonpositive pre-log transmission.
            # Weighted penalties can exceed one. Mark invalid trials explicitly
            # in the auxiliary result and give L-BFGS-B a finite barrier.
            return jax.lax.cond(
                valid,
                lambda: (score(images[:, :6], train), score(images[:, 6:], validation)),
                lambda: (jnp.float64(1e12), jnp.float64(jnp.inf)),
            )

        self.score = jax.jit(objective)
        self.value_gradient = jax.jit(jax.value_and_grad(objective, has_aux=True))

    def forward(self, params):
        with self.lock:
            self.last = None
            transmission = self.bank.forward(np.asarray(params))
            self.last = np.array(params)
            self.bank.last_context = id(self)
            self.valid = bool(float(transmission.min()) > 0)
            if not self.valid:
                return np.zeros((2, 9, 256, 256), 'f'), np.bool_(False)
            images = cp.stack(
                [
                    bp.forward(ramp.forward(cp.ascontiguousarray(transmission[h::2])))
                    for h, (ramp, bp) in enumerate(zip(self.ramps, self.bp))
                ]
            )
            return images.get(), np.bool_(True)

    def adjoint(self, params, cotangent):
        with self.lock:
            if not np.array_equal(self.last, params) or self.bank.last_context != id(self):
                self.forward(params)
            if not self.valid:
                return np.zeros(6, dtype='d')
            gradient = cp.empty((13000, 2528), dtype='f')
            for h, (ramp, bp) in enumerate(zip(self.ramps, self.bp)):
                gradient[h::2] = ramp.adjoint(bp.adjoint(cp.asarray(np.asarray(cotangent)[h])))
            return np.asarray(self.bank.adjoint(gradient), dtype=np.float64)

    def check(self, batches):
        """Compare with independent native full slices and centered differences of the actual loss."""
        x = model.encode(model.START)
        errors = {}
        for name, p in [
            ('no_phase_retrieval', np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0])),
            ('check', model.START),
        ]:
            reference = metrics.crop(model.DEVELOPMENT, self.context + '__' + name)[:, :9]
            test, valid = self.forward(p)
            assert valid
            rel = np.linalg.norm(test - reference, axis=(-2, -1)) / np.linalg.norm(reference, axis=(-2, -1))
            errors[name] = float(rel.max())
            print(self.context, name, 'worst crop relative RMS', errors[name], flush=True)
            assert np.isfinite(test).all() and errors[name] < 1.0e-3
        (loss, _), grad = self.value_gradient(x, *batches)
        grad = np.asarray(grad)
        steps = [0.004, 0.002]

        def finite_difference(point, h):
            def f(y):
                return float(self.score(y, *batches)[0])

            return np.array([(f(point + e) - f(point - e)) / (2 * h) for e in h * np.eye(6)])

        differences = [finite_difference(x, h) for h in steps]
        other = model.encode(model.ALT_START)
        other_grad = np.asarray(self.value_gradient(other, *batches)[1])
        other_fd = finite_difference(other, steps[-1])
        other_rel = np.linalg.norm(other_grad - other_fd) / np.linalg.norm(other_grad)
        assert other_rel < 0.02

        # Independently verify the transpose on the full parity sinogram.
        rng = np.random.default_rng(744)
        sino = cp.asarray(rng.standard_normal((6500, 2528), dtype='f'))
        dual = cp.asarray(rng.standard_normal((9, 256, 256), dtype='f'))
        lhs = cp.sum(self.bp[1].forward(sino) * dual, dtype='d')
        rhs = cp.sum(self.bp[1].adjoint(dual) * sino, dtype='d')
        dot_error = float(abs(lhs - rhs) / (abs(lhs) + abs(rhs)))
        assert dot_error < 1.0e-4
        rel = np.linalg.norm(differences - grad, axis=1) / np.linalg.norm(grad)
        # Smear sensitivity is much smaller than the other five components.
        # A longer centered difference keeps it above float32 cancellation noise.
        component_check = differences[-1].copy()
        shift = 0.01 * np.eye(6)[5]
        component_check[5] = (
            float(self.score(x + shift, *batches)[0]) - float(self.score(x - shift, *batches)[0])
        ) / 0.02
        result = dict(
            smear_check_step=0.01,
            smear_check_fd=component_check[5],
            context=self.context,
            relative_crop_error=errors,
            transpose_dot_error=dot_error,
            alternate_physical_start=model.ALT_START.tolist(),
            alternate_gradient=other_grad.tolist(),
            alternate_step=steps[-1],
            alternate_central_difference=other_fd.tolist(),
            alternate_relative_l2=float(other_rel),
            loss=float(loss),
            gradient=grad.tolist(),
            normalized_steps=steps,
            central_differences=np.asarray(differences).tolist(),
            relative_l2=rel.tolist(),
            max_abs_error=float(abs(differences[-1] - grad).max()),
        )
        print('Gradient check', result, flush=True)
        (metrics.WORK / (self.context + '.json')).write_text(
            json.dumps(result, indent=2, allow_nan=False) + '\n'
        )
        assert max(rel) < 0.02
        np.testing.assert_allclose(grad, component_check, atol=2e-4, rtol=0.02)
