"""Short full-model searches for staged MAP initialization."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from numpyro.infer.util import initialize_model, log_density
from numpyro.infer.initialization import init_to_median
from numpyro.distributions import biject_to
from scipy.optimize import minimize


def screen(model, seed, starts):
    """Select a finite constrained MAP candidate before the continuum fit.

    Score the original log density, with support transforms used only for
    optimization. The first candidate starts at the prior median estimate.
    """
    if not isinstance(starts, int) or starts < 1:
        raise ValueError("map_screen_starts must be a positive integer when enabled")

    info = initialize_model(
        jax.random.PRNGKey(seed), model, init_strategy=init_to_median(num_samples=15)
    )
    base, unpack = ravel_pytree(info.param_info.z)
    trans = {k: biject_to(info.model_trace[k]["fn"].support) for k in info.param_info.z}

    def constrained(vec):
        return {k: trans[k](v) for k, v in unpack(vec).items()}

    def loss(vec):
        return -log_density(model, (), {}, constrained(vec))[0]

    vg = jax.jit(jax.value_and_grad(loss))

    def f(x):
        v, g = vg(jnp.asarray(x, dtype=base.dtype))
        return float(v), np.asarray(g, dtype=float)

    rng = np.random.default_rng(seed + 1973)
    best = np.inf
    for i in range(starts):
        x = np.array(base, dtype=float)
        if i:
            x += rng.normal(size=x.shape) * (0.35 if i % 2 else 0.75)
        val, grad = f(x)
        score = np.inf
        if np.isfinite(val) and np.isfinite(grad).all():
            res = minimize(
                f,
                x,
                jac=True,
                method="L-BFGS-B",
                options=dict(maxiter=24, maxls=10, maxfun=48),
            )
            end, g = f(res.x)
            if np.isfinite(end) and np.isfinite(g).all() and end < val:
                x, score = res.x, end
            else:
                score = val
        if score < best:
            best, chosen = score, x
    if not np.isfinite(best):
        raise ValueError("No finite fast start")
    return {k: np.asarray(v) for k, v in constrained(jnp.asarray(chosen)).items()}
