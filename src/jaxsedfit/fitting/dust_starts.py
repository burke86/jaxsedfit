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

    return point, _apply_targets(refiner, point, overrides)


def _apply_targets(refiner, point, overrides):
    """Set physical sample sites in place only when their inverse is finite."""
    applied = {}
    for name, target in overrides.items():
        transform = refiner.transforms[name]
        value = jnp.full_like(point[name], target)
        # Respect narrower user priors and custom Laplace bijections.
        raw = transform.inv(value)
        if np.isfinite(raw).all() and np.allclose(transform(raw), value):
            point[name] = value
            applied[name] = float(target)
    return applied


def photometry_starts(refiner, context, methods, component_model, initial_points):
    """Restart joint fits with the disk normalized to optical PSF photometry."""
    if methods is None or not np.any(getattr(context, "spec_mask", False)):
        return
    flux = np.asarray(context.fluxes)
    wave = np.asarray(context.filter_effective_wavelength_jax)
    mask = (np.asarray(context.data_mask) & ~np.asarray(context.upper_limits)
            & np.isfinite(flux) & (flux > 0.) & (np.asarray(methods) == "psf")
            & (wave >= 3000.) & (wave <= 10000.))
    if not mask.any():
        return

    def component(point, name):
        trace = handlers.trace(handlers.substitute(component_model, data=point)).get_trace()
        return np.asarray(trace[name]["value"])

    for index, initial in initial_points.items():
        if "log_agn_amp" not in initial:
            continue
        point = dict(initial)
        ebv = (.005, .01, .015, .02)[index]
        fraction = (.55, .70, .85, .95)[index]
        reset = dict(spectral_continuum_tilt=0., log_spectrum_scale=0.,
                     spectrum_agn_variability_z=0., agn_variability_index=.5,
                     ebv_agn=ebv, log_ebv_agn=np.log(ebv),
                     agn_systematics_width=.12, log_agn_systematics_width=np.log(.12))
        applied = _apply_targets(refiner, point, {k: v for k, v in reset.items() if k in point})
        # log_agn_amp is the natural log of the disk luminosity. Use the
        # reddened photometric state, before epoch and spectrum adjustments.
        disk = component(point, "disk_fluxes")
        valid = mask & np.isfinite(disk) & (disk > 0.)
        if not valid.any():
            continue
        scale = fraction * np.median(flux[valid] / disk[valid])
        if not np.isfinite(scale) or scale <= 0.:
            continue
        amplitude = point["log_agn_amp"] + np.log(scale)
        applied.update(_apply_targets(refiner, point, {"log_agn_amp": amplitude}))
        if "log_agn_amp" not in applied:
            continue
        # A large additive Balmer continuum can otherwise hide the new disk.
        if "spectral_balmer_norm" in point:
            balmer = component(point, "spectral_balmer_photometry")
            ratio = np.median(balmer[valid] / flux[valid])
            if np.isfinite(ratio) and ratio > .08:
                norm = point["spectral_balmer_norm"] * (.08 / ratio)
                applied.update(_apply_targets(refiner, point, {"spectral_balmer_norm": norm}))
        yield index, point, applied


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
