"""AGNConfig.spectrum_calibration_on_all_light: scope of the spectral calibration.

False: the calibration multiplies the supplied continuum (host + disk + torus) and the BAL continuum
only. True (default): it also multiplies broad and narrow lines, Fe II, the Balmer continuum and the high-order Balmer lines, i.e.
all light in the spectrum, as an instrumental throughput error does. The host is already in the calibrated continuum
in both cases. The photometric branch does not see the calibration either way.
"""
import jax
import numpy as np
from numpyro import handlers

from jaxsedfit.config import AGNConfig
from jaxsedfit.context.build import build_model_context
from jaxsedfit.model.sed import grahsp_photometric_model
from jaxsedfit.spectral.components import SpectralComponentConfig, evaluate_joint_spectral_components
from test_spectral_speedups import _joint_config, fake_ssp  # noqa: F401

jax.config.update("jax_enable_x64", True)
WAVE = np.linspace(4000.0, 8000.0, 400)
TILT = {"spectral_continuum_tilt": 0.14}


def _components(all_light, data=None):
    cfg = SpectralComponentConfig(
        use_lines=True, use_balmer_continuum=True, multiplicative_tilt=True,
        calibration_on_all_light=all_light,
    )
    fn = lambda: evaluate_joint_spectral_components(WAVE, 0.5, np.ones_like(WAVE), config=cfg, site_prefix="spectral")
    tr = handlers.trace(handlers.substitute(handlers.seed(fn, 0), data={**TILT, **(data or {})})).get_trace()
    out = handlers.substitute(handlers.seed(fn, 0), data={**TILT, **(data or {})})()
    return tr, out


def _latent(tr):
    return {k: s["value"] for k, s in tr.items() if s["type"] == "sample" and not s.get("is_observed", False)}


def test_defaults_on():
    assert AGNConfig().fit_spectrum_tilt
    assert AGNConfig().spectrum_calibration_on_all_light is True
    assert SpectralComponentConfig().calibration_on_all_light is True


def test_on_multiplies_every_component_by_the_calibration():
    tr, off = _components(False)
    _, on = _components(True, _latent(tr))
    calibration = np.asarray(off["continuum"])  # continuum input is one, so this is the calibration curve
    assert np.ptp(calibration) > 0.05
    np.testing.assert_array_equal(np.asarray(on["continuum"]), np.asarray(off["continuum"]))
    for key in ("line_broad", "line_narrow", "lines", "feii", "balmer", "balmer_series"):
        np.testing.assert_allclose(np.asarray(on[key]), calibration * np.asarray(off[key]), rtol=1e-12, atol=0.0, err_msg=key)
    assert np.any(np.asarray(off["lines"]) > 0.0) and np.any(np.asarray(off["balmer"]) > 0.0)
    total = np.asarray(on["continuum"]) + np.asarray(on["lines"]) + np.asarray(on["feii"]) + np.asarray(on["balmer"])
    np.testing.assert_allclose(np.asarray(on["total"]), total, rtol=1e-12)


def _trace_joint(cfg, data=None):
    ctx = build_model_context(cfg)
    fn = lambda: grahsp_photometric_model(ctx, include_components=True)
    return handlers.trace(handlers.substitute(handlers.seed(fn, 0), data=data or {})).get_trace()


def _tilt_config(**agn):
    cfg = _joint_config()
    cfg.agn.fit_spectrum_tilt = True
    for key, value in agn.items():
        setattr(cfg.agn, key, value)
    return cfg


def test_default_matches_explicit_all_light(fake_ssp):
    default = _trace_joint(_tilt_config(), TILT)
    on = _trace_joint(_tilt_config(spectrum_calibration_on_all_light=True), _latent(default))
    for name, site in default.items():
        if site["type"] in ("sample", "deterministic"):
            np.testing.assert_array_equal(np.asarray(on[name]["value"]), np.asarray(site["value"]), err_msg=name)


def test_joint_model_on_leaves_the_photometry_unchanged(fake_ssp):
    default = _trace_joint(_tilt_config(), TILT)
    off = _trace_joint(_tilt_config(spectrum_calibration_on_all_light=False), _latent(default))
    for name in ("pred_fluxes", "spec_continuum_model_fluxes", "spec_disk_model_fluxes", "spec_host_model_fluxes"):
        np.testing.assert_array_equal(np.asarray(off[name]["value"]), np.asarray(default[name]["value"]), err_msg=name)
