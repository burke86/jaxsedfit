"""Initial conditions and diagnostic triggers for AGN Laplace fits."""

import jax.numpy as jnp
import numpy as np
from numpyro import handlers
from numpyro.infer import init_to_median


def dust_start(refiner, variant, *, seed=None, parent=None):
    """Start independently near prior medians or reset only dust at a fitted point."""
    if parent is None:
        seeded = handlers.seed(refiner.model, rng_seed=seed)
        trace = handlers.trace(handlers.substitute(seeded, substitute_fn=init_to_median())).get_trace()
        point = {name: trace[name]["value"] for name in refiner.transforms}
    else:
        point = dict(parent)

    lam, fc, noise = [(2., .20, .10), (2.8, .45, .15)][variant]
    targets = dict(hot_lam=lam, hot_fcov=fc, agn_systematics_width=noise,
                   hot_width=.40, cool_lam=17., cool_width=.42, fcov=.40)
    overrides = {}
    for name, value in targets.items():
        if name in point:
            overrides[name] = value
        elif "log_" + name in point:
            overrides["log_" + name] = np.log(value)
    if parent is None:
        if "log_stellar_mass" in point:
            overrides["log_stellar_mass"] = (9.5, 10.8)[variant]
        if "log_agn_amp" in point:
            # The default prior is centered four natural-log units below
            # the photometric upper envelope. Explore bright and mixed cases.
            prior = trace["log_agn_amp"]["fn"]
            center = getattr(prior, "loc", point["log_agn_amp"])
            overrides["log_agn_amp"] = center + (3.8, 2.)[variant]

    applied = {}
    for name, target in overrides.items():
        transform = refiner.transforms[name]
        value = jnp.full_like(point[name], target)
        # Respect narrower user priors and custom Laplace bijections.
        raw = transform.inv(value)
        if np.isfinite(raw).all() and np.allclose(transform(raw), value):
            point[name] = value
            applied[name] = float(target)
    return point, applied


def dust_diagnostics(model, point):
    """Use the same errors and masks as the fitted likelihood."""
    trace = handlers.trace(handlers.substitute(model, data=point)).get_trace()
    metrics = {name: float(trace[name]["value"])
               for name in ("sed_reduced_chi2", "agn_systematics_width") if name in trace}
    if "log_agn_systematics_width" in point:
        metrics["agn_systematics_width"] = float(jnp.exp(point["log_agn_systematics_width"]))
    metrics["suspicious"] = (metrics.get("sed_reduced_chi2", 0.) > 5.
                             or metrics.get("agn_systematics_width", 0.) > .5)
    return metrics
