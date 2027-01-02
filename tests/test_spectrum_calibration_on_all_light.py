import jax
import numpy as np
from numpyro import handlers

from jaxsedfit.config import AGNConfig
from jaxsedfit.context.build import build_model_context
from jaxsedfit.model.sed import grahsp_photometric_model
from jaxsedfit.spectral.components import SpectralComponentConfig, evaluate_joint_spectral_components
from jaxsedfit.spectral.defaults import build_default_bal_components
from test_spectral_speedups import _joint_config, fake_ssp  # noqa: F401

jax.config.update("jax_enable_x64", True)
WAVE = np.linspace(4000.0, 8000.0, 400)
TILT = {"spectral_continuum_tilt": 0.14}


def _components(data=None):
    cfg = SpectralComponentConfig(
        use_lines=True, use_balmer_continuum=True, multiplicative_tilt=True,
    )
    fn = lambda: evaluate_joint_spectral_components(WAVE, 0.5, np.ones_like(WAVE), config=cfg, site_prefix="spectral")
    tr = handlers.trace(handlers.substitute(handlers.seed(fn, 0), data={**TILT, **(data or {})})).get_trace()
    out = handlers.substitute(handlers.seed(fn, 0), data={**TILT, **(data or {})})()
    return tr, out


def _latent(tr):
    return {k: s["value"] for k, s in tr.items() if s["type"] == "sample" and not s.get("is_observed", False)}


def test_defaults_on():
    assert AGNConfig().fit_spectrum_tilt


def test_tilt_multiplies_every_spectral_component_once():
    tr, on = _components()
    _, off = _components({**_latent(tr), "spectral_continuum_tilt": 0.0})
    calibration = np.asarray(on["continuum"])
    assert np.ptp(calibration) > 0.05
    np.testing.assert_allclose(off["continuum"], 1.)
    for key in ("line_broad", "line_narrow", "lines", "feii", "balmer", "balmer_series"):
        np.testing.assert_allclose(np.asarray(on[key]), calibration * np.asarray(off[key]), rtol=1e-12, atol=0.0, err_msg=key)
    assert np.any(np.asarray(off["lines"]) > 0.0) and np.any(np.asarray(off["balmer"]) > 0.0)
    total = np.asarray(on["continuum"]) + np.asarray(on["lines"]) + np.asarray(on["feii"]) + np.asarray(on["balmer"])
    np.testing.assert_allclose(np.asarray(on["total"]), total, rtol=1e-12)


def _trace_joint(cfg, data=None):
    ctx = build_model_context(cfg)
    fn = lambda: grahsp_photometric_model(ctx, include_components=True)
    return handlers.trace(handlers.substitute(handlers.seed(fn, 0), data=data or {})).get_trace()


def test_tilt_leaves_photometry_unchanged(fake_ssp):
    cfg = _joint_config()
    cfg.agn.fit_spectrum_tilt = True
    tilted = _trace_joint(cfg, TILT)
    flat = _trace_joint(cfg, {**_latent(tilted), "spectral_continuum_tilt": 0.0})
    np.testing.assert_array_equal(flat["pred_fluxes"]["value"], tilted["pred_fluxes"]["value"])
    assert np.any(np.asarray(flat["pred_spectrum_fluxes"]["value"]) != tilted["pred_spectrum_fluxes"]["value"])


def test_bal_joint_spectrum_tilts_once_at_nonunit_scale(fake_ssp):
    cfg = _joint_config(redshift=2.5)
    cfg.agn.custom_components = build_default_bal_components(np.ones(3))
    cfg.likelihood.fit_spectrum_scale = True
    tilted = _trace_joint(cfg, {
        **TILT,
        "log_spectrum_scale": np.log(1.7),
        "spectral_custom_bal_tau_peak": 2.0,
        "spectral_custom_bal_covering": 0.6,
    })
    flat = _trace_joint(cfg, {**_latent(tilted), "spectral_continuum_tilt": 0.0})
    wave = np.asarray(cfg.spectroscopy.wave_obs)
    calibration = (wave / np.median(wave)) ** TILT["spectral_continuum_tilt"]
    np.testing.assert_allclose(tilted["spectrum_scale_fit"]["value"], 1.7)
    assert np.min(tilted["spectral_bal_transmission"]["value"]) < 0.6
    np.testing.assert_allclose(
        tilted["pred_spectrum_fluxes"]["value"],
        calibration * flat["pred_spectrum_fluxes"]["value"],
        rtol=1e-12,
    )
    np.testing.assert_array_equal(flat["pred_fluxes"]["value"], tilted["pred_fluxes"]["value"])
