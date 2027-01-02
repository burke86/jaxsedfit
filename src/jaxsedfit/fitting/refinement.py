"""Refine single-object Laplace modes in the coordinates of their Hessian."""
import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.optimize import minimize

from .approximate import _unconstrained_potential, latent_sites, site_transforms

# Smallest curvature used to scale a gradient (a width of 2 in unconstrained space).
_CURVATURE_FLOOR = 0.25
_NEGATIVE_CURVATURE = -1e-5
_NEWTON_STEPS = 60


def _scaled_gradient(g, w, u):
    """Gradient along each Hessian eigenvector times the posterior width."""
    return (g @ u) / np.sqrt(np.maximum(w, _CURVATURE_FLOOR))


def _scaled_basis(h):
    """Eigenvalues and directions of h after scaling each coordinate by its curvature."""
    scale = 1 / np.sqrt(np.maximum(np.abs(np.diag(h)), 0.1))
    w, u = np.linalg.eigh(scale[:, None] * h * scale)
    return w, scale[:, None] * u


def _settle(x, basis, w, evaluate):
    """Lower the potential along the stiff directions only: back to a valley floor."""
    stiff = w > 1e-2 * w[-1]
    value, g = evaluate(x)
    for _ in range(4):
        if not np.isfinite(value):
            break
        trial = x - basis @ np.where(stiff, (g @ basis) / np.maximum(w, 1e-14), 0.0)
        trial_value, trial_g = evaluate(trial)
        if not trial_value < value:
            break
        x, value, g = trial, trial_value, trial_g
    return x, value, g


class LaplaceRefiner:
    """Share compiled derivatives across the starts of one model.

    A mode is certified when no Hessian eigenvalue is negative and the
    remaining offset, measured in posterior widths, is small. Tightly
    constrained parameters are therefore not held to a stricter standard than
    loosely constrained ones. In a narrow curved valley a large gradient across
    the valley can hide a slope along it, so when any raw gradient exceeds 1 the
    same checks must hold again after a Newton step, with a new gradient and
    Hessian.
    """

    def __init__(self, model):
        self.model = model
        sites = latent_sites(model)
        self.transforms = site_transforms(sites)
        # Use the same change of variables for refinement, curvature and draws.
        for name, site in sites.items():
            transform = getattr(site["fn"], "laplace_transform", None)
            if transform is not None:
                self.transforms[name] = transform()
        self.has_hot_dust = any(k in self.transforms for k in ("hot_lam", "log_hot_lam"))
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
            scaled = _scaled_gradient(g, w, u)
            if 0.5 * scaled @ scaled < 3e-7 and w[0] >= _NEGATIVE_CURVATURE:
                break
            if w[0] < _NEGATIVE_CURVATURE and stage >= 4 and stage < 10:
                # Try both signs along the most negative direction before restarting.
                trials = [x + t * u[:, 0] for t in (-1.2, 1.2, -.08, .08, -.001, .001)]
                for trial in trials:
                    score, _ = evaluate(trial)
                    if np.isfinite(score) and score < value:
                        x, value = trial, score
                h = curvature(x)

        x, value, h, checks = self._check(x, evaluate, curvature)
        if not checks["certified"]:
            x, newton_steps = self._newton(x, evaluate, curvature)
            steps += newton_steps
            x, value, h, checks = self._check(x, evaluate, curvature)
        checks["certified"] = bool(checks["certified"] and value <= initial)
        diagnostics = dict(initial_potential=initial, iterations=steps, **checks)
        sites = unravel(jnp.asarray(x, self.dtype))
        physical = {k: t(sites[k]) for k, t in self.transforms.items()}
        return physical, value, diagnostics, (jnp.asarray(x, self.dtype), jnp.asarray(h, self.dtype))

    @staticmethod
    def _check(x, evaluate, curvature):
        """Test the offset at x, and again after a Newton step if the gradient is large.

        A point with a small offset and a raw gradient below 1 is accepted as it
        is. With a larger gradient the point may lie on the wall of a narrow
        valley, where the gradient across it inflates the curvature along it.
        Such points are first moved to the valley floor and must pass twice.
        The lower of the two points is returned.
        """
        value, g = evaluate(x)
        h = curvature(x)
        w, u = np.linalg.eigh(h)
        scaled = _scaled_gradient(g, w, u)
        decrement = float(0.5 * scaled @ scaled)
        steepest = float(np.max(abs(g)))
        if np.isfinite(value) and w[0] >= _NEGATIVE_CURVATURE and decrement < .001 and steepest < 1:
            return x, value, h, dict(
                max_gradient=steepest, scaled_gradient=float(np.max(abs(scaled))), decrement=decrement,
                newton_change=None, min_eigenvalue=float(w[0]), certified=True,
            )
        w, basis = _scaled_basis(h)
        x, value, g = _settle(x, basis, w, evaluate)
        h = curvature(x)
        offsets, points = [], [(x, value, g, h)]
        for _ in range(2):
            w, u = np.linalg.eigh(h)
            scaled = _scaled_gradient(g, w, u)
            offsets.append((float(np.max(abs(scaled))), float(0.5 * scaled @ scaled), -float(w[0])))
            if len(points) == 2:
                break
            trial = x - u @ (scaled / np.sqrt(np.maximum(w, _CURVATURE_FLOOR)))
            trial, trial_value, trial_g = _settle(trial, *reversed(_scaled_basis(h)), evaluate)
            if not np.isfinite(trial_value):
                offsets.append((np.inf, np.inf, np.inf))
                break
            g, h = trial_g, curvature(trial)
            points.append((trial, trial_value, g, h))
        change = abs(points[-1][1] - value) if len(points) == 2 else np.inf
        x, value, g, h = min(points, key=lambda point: point[1])
        scaled_gradient, decrement, lowest = np.max(offsets, axis=0)
        certified = np.isfinite(value) and -lowest >= _NEGATIVE_CURVATURE and decrement < .001 and change < .001
        return x, value, h, dict(
            max_gradient=float(np.max(abs(g))), scaled_gradient=float(scaled_gradient),
            decrement=float(decrement), newton_change=float(change),
            min_eigenvalue=-float(lowest), certified=bool(certified),
        )

    @staticmethod
    def _newton(x, evaluate, curvature):
        """Finish with trust-region Newton steps when L-BFGS-B stalls.

        Steps use the absolute curvature, so they descend away from saddle
        points instead of converging to them. At a saddle, where the gradient
        vanishes, both signs of the most negative direction are tried. Each
        step is followed by corrections along the stiff directions, which return
        it to the floor of a curved valley.
        """
        radius = 1.0
        value, g = evaluate(x)
        h = curvature(x)
        count = 0
        while count < _NEWTON_STEPS and radius > 1e-8:
            count += 1
            w, basis = _scaled_basis(h)
            size = np.maximum(abs(w), 1e-14)
            q = g @ basis
            if 0.5 * np.sum(q**2 / size) < 1e-9 and w[0] >= 0:
                break
            steps = [-q / size]
            if w[0] < 0:
                for sign in (-1, 1):
                    side = steps[0].copy()
                    side[0] = sign * radius / np.sqrt(size[0])
                    steps.append(side)
            # Radius in posterior widths, with at most 2 in any unconstrained coordinate.
            steps = [p * min(1.0, radius / max(np.linalg.norm(p * np.sqrt(size)), 1e-300),
                             2.0 / max(np.max(abs(basis @ p)), 1e-300)) for p in steps]
            trials = [_settle(x + basis @ p, basis, w, evaluate) for p in steps]
            scores = [score if np.isfinite(score) else np.inf for _, score, _ in trials]
            best = int(np.argmin(scores))
            if scores[best] < value:
                predicted = -(q @ steps[best] + 0.5 * np.sum(w * steps[best]**2))
                ratio = (value - scores[best]) / predicted if predicted > 0 else 1.0
                x, value, g = trials[best]
                h = curvature(x)
                radius = min(radius * 2, 100.0) if ratio > 0.5 else radius * (0.5 if ratio < 0.1 else 1.0)
            else:
                radius = min(radius, np.linalg.norm(steps[best] * np.sqrt(size))) * 0.25
        return x, count
