"""The quasar host mass and UV priors apply once to the shared source."""

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from numpyro.handlers import seed, substitute, trace

from jaxsedfit.context.build import build_model_context
from jaxsedfit.model.constants import GRAHSP_BIATTENUATION_BREAK_A
from jaxsedfit.model.dust import _attenuation_curve
from jaxsedfit.model.sed import grahsp_photometric_model
from jaxsedfit.model.stellar import _build_host_state
from test_model_assembly import _cfg, _fixed_component_data, _patch_ssp, _site


def _trace(context, data, components=False):
    model = substitute(grahsp_photometric_model, data=data)
    return trace(seed(model, 13)).get_trace(context, include_components=components)


@pytest.mark.parametrize("spectroscopy", [False, True])
def test_quasar_host_uv_uses_escaping_stellar_light_once(monkeypatch, spectroscopy):
    _patch_ssp(monkeypatch)
    cfg = _cfg(spectroscopy_enabled=spectroscopy, n_wave=256)
    cfg.prior_config.stellar_mass = None
    context = build_model_context(cfg)
    tr = _trace(context, _fixed_component_data(), True)
    mass = tr["log_stellar_mass"]["fn"]
    assert isinstance(mass, dist.Normal)
    np.testing.assert_allclose([mass.loc, mass.scale], [10.8, 0.5])
    fixed = {k: v["value"] for k, v in tr.items() if v["type"] == "sample" and not v["is_observed"]}
    fixed["log_stellar_mass"] = jnp.asarray(10.8)

    # Compute escaping stellar light independently with the foreground screen.
    state = seed(substitute(_build_host_state, data=fixed), 13)(
        context, cfg.prior_config.to_mapping(), full_output=True, redshift=context.fixed_redshift_jax
    )
    wave = context.rest_wave_jax
    curve = _attenuation_curve(wave, -1.2, -3.0, 1.2, GRAHSP_BIATTENUATION_BREAK_A)
    galaxy = jnp.exp(fixed["log_ebv_gal"])
    stellar = state["host_rest"] * 10 ** (-0.4 * galaxy * curve)
    uv = jnp.interp(2800.0, wave, stellar)
    rate = 1.09e-10 * 3.3 * (2800.0 * uv / 3.828e26) / 10**10.8 * 1e9
    for components in (True, False):
        result = _trace(context, fixed, components)
        np.testing.assert_allclose(result["stellar_escaping_uv_specific_rate_gyr_inv"]["value"], rate)
        np.testing.assert_allclose(result["stellar_escaping_uv_specific_rate_prior"]["fn"].log_factor, -rate / 0.60)


def test_uv_rate_tracks_birth_cloud_attenuated_stellar_light(monkeypatch):
    _patch_ssp(monkeypatch)
    rates = []
    for enabled in (False, True):
        cfg = _cfg(n_wave=256)
        cfg.galaxy.differential_attenuation = enabled
        cfg.galaxy.old_to_young_ebv_ratio = 0.44
        context = build_model_context(cfg)
        tr = _trace(context, _fixed_component_data(), components=True)
        uv = np.interp(2800.0, context.rest_wave_jax, _site(tr, "host_rest_sed"))
        mass = 10.0 ** _site(tr, "log_stellar_mass")
        expected = 1.09e-10 * 3.3 * (2800.0 * uv / 3.828e26) / mass * 1e9
        rates.append(_site(tr, "stellar_escaping_uv_specific_rate_gyr_inv"))
        np.testing.assert_allclose(rates[-1], expected)
    assert 0 < rates[1] < rates[0]


@pytest.mark.parametrize("host,agn,kind", [(False, True, 1), (True, False, 1), (True, True, 2)])
def test_uv_factor_only_applies_to_quasar_hosts(monkeypatch, host, agn, kind):
    _patch_ssp(monkeypatch)
    cfg = _cfg(fit_host=host, fit_agn=agn)
    cfg.agn.agn_type = kind
    cfg.prior_config.stellar_mass = None
    tr = _trace(build_model_context(cfg), _fixed_component_data())
    assert "stellar_escaping_uv_specific_rate_prior" not in tr
    if host:
        assert isinstance(tr["log_stellar_mass"]["fn"], dist.StudentT)


def test_quasar_host_respects_user_mass_prior(monkeypatch):
    _patch_ssp(monkeypatch)
    cfg = _cfg()
    cfg.prior_config.stellar_mass = dist.Normal(10.3, 0.4)
    tr = _trace(build_model_context(cfg), _fixed_component_data())
    prior = tr["log_stellar_mass"]["fn"]
    np.testing.assert_allclose([prior.loc, prior.scale], [10.3, 0.4])
    assert "stellar_escaping_uv_specific_rate_prior" in tr


def test_quasar_host_needs_uv_grid_coverage():
    with pytest.raises(ValueError, match="2800"):
        _cfg(rest_wave_max=2500.0).validate()
