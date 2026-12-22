"""Refine single-object Laplace modes in the coordinates of their Hessian."""
import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.optimize import minimize

from .approximate import _unconstrained_potential, latent_sites, site_transforms


class LaplaceRefiner:
    """Share compiled derivatives across the four starts of one model."""

    def __init__(self, model):
        self.model = model
        sites = latent_sites(model)
        self.transforms = site_transforms(sites)
        # Use the same change of variables for refinement, curvature and draws.
        for name, site in sites.items():
            transform = getattr(site["fn"], "laplace_transform", None)
            if transform is not None:
                self.transforms[name] = transform()
        self.unravel = None

    def refine(self, point):
        flat, unravel = ravel_pytree({
            k: t.inv(jnp.asarray(point[k])) for k, t in self.transforms.items()
        })
        if self.unravel is None:
            self.unravel = unravel
            potential = _unconstrained_potential(self.model, (), self.transforms, unravel)
            self.vg = jax.jit(jax.value_and_grad(potential))
            self.hessian = jax.jit(jax.hessian(potential))
            self.dtype = flat.dtype

        def evaluate(x):
            loss, g = self.vg(jnp.asarray(x, self.dtype))
            return float(loss), np.asarray(g, dtype=float)

        def curvature(x):
            h = np.asarray(self.hessian(jnp.asarray(x, self.dtype)), dtype=float)
            if not np.isfinite(h).all():
                raise FloatingPointError("Nonfinite Laplace curvature")
            return (h + h.T) / 2

        x = np.asarray(flat, dtype=float)
        initial, _ = evaluate(x)
        if not np.isfinite(initial):
            raise FloatingPointError("Invalid unconstrained seed")
        h = curvature(x)
        steps = 0
        for stage, budget in enumerate((190, 95, 65, 60, 50, 180, 180, 200, 220, 240, 280)):
            # Scale by diagonal curvature first, then whiten the correlated directions.
            scale = 1 / np.sqrt(np.maximum(np.abs(np.diag(h)), 0.1))
            basis = np.diag(scale)
            if stage and stage != 8:
                eig, vec = np.linalg.eigh(scale[:, None] * h * scale)
                basis = scale[:, None] * vec / np.sqrt(np.maximum(abs(eig), 0.002))

            def objective(q):
                value, g = evaluate(x + basis @ q)
                return value, basis.T @ g

            opt = minimize(objective, np.zeros_like(x), jac=True, method="L-BFGS-B",
                           options=dict(maxiter=budget, maxcor=25, ftol=3e-14, gtol=3e-6, maxls=35))
            steps += int(opt.nit)
            candidate = x + basis @ opt.x
            if evaluate(candidate)[0] <= evaluate(x)[0]:
                x = candidate
            value, g = evaluate(x)
            h = curvature(x)
            w, u = np.linalg.eigh(h)
            decrement = float(0.5 * np.sum((g @ u)**2 / np.maximum(w, 0.25)))
            grad = float(np.max(abs(g)))
            if decrement < 3e-7 and w[0] >= -1e-5 and grad < 0.1:
                break
            if w[0] < -1e-5 and stage >= 4 and stage < 10:
                # Try both signs along the most negative direction before restarting.
                trials = [x + t * u[:, 0] for t in (-1.2, 1.2, -.08, .08, -.001, .001)]
                for trial in trials:
                    score, _ = evaluate(trial)
                    if np.isfinite(score) and score < value:
                        x, value = trial, score
                h = curvature(x)

        valid = bool(np.isfinite(value) and value <= initial and w[0] >= -1e-5
                     and grad < 1 and decrement < .001)
        diagnostics = dict(initial_potential=initial, iterations=steps, max_gradient=grad,
                           decrement=decrement, min_eigenvalue=float(w[0]), certified=valid)
        sites = unravel(jnp.asarray(x, self.dtype))
        physical = {k: t(sites[k]) for k, t in self.transforms.items()}
        return physical, value, diagnostics, (jnp.asarray(x, self.dtype), jnp.asarray(h, self.dtype))
