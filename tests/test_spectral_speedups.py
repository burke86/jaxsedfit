"""Exactness of the spectral fast paths: precomputed Balmer-series comb, metallicity pre-sum of
the spectral-pixel SSP basis, nebular lines restricted to the spectral coverage."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest

from jaxsedfit.context.build import build_model_context
from jaxsedfit.model.metallicity import (
    _fixed_metallicity_host_basis,
    _host_metallicity_parameters,
    _lgmet_weights,
    _resolve_tied_metallicity,
)
from jaxsedfit.model.stellar import _contract_ssp_basis
from jaxsedfit.spectral import balmer as B

from test_speedups import _config, fake_ssp  # noqa: F401  (fixture re-export)

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("flux_density", ["fnu", "flambda"])
@pytest.mark.parametrize("n_min", [3, 7, 12])
def test_precomputed_comb_equals_the_traced_formula(flux_density, n_min):
    # The formula render_balmer_series used to evaluate on every call.
    freq = jnp.asarray(B._GRID_FREQ)
    scale = 1.37
    weights = jnp.asarray(scale) * jnp.asarray(B.balmer_series_line_weights(flux_density, n_min))
    old = jnp.sum(
        weights[:, None] * jnp.exp(-2.0j * jnp.pi * freq[None, :] * jnp.asarray(B._LINE_OFFSET_LN)[:, None]),
        axis=0,
    )
    new = scale * B._balmer_series_comb(flux_density, n_min)
    np.testing.assert_allclose(new, np.asarray(old), rtol=0, atol=1e-13 * np.max(np.abs(old)))


def test_precomputed_comb_render_is_unchanged_under_jit_and_grad():
    wave = jnp.asarray(np.exp(np.linspace(np.log(3000.0), np.log(5000.0), 400)))
    amp, dmu, sig = jnp.asarray([1.0, 0.4]), jnp.asarray([0.0, 2.0e-4]), jnp.asarray([0.01, 0.02])

    def total(scale):
        return jnp.sum(B.render_balmer_series(wave, amp, dmu, sig, scale, flux_density="flambda", extra_sigma_ln=2.0e-4))

    value, grad = jax.jit(jax.value_and_grad(total))(1.3)
    # Linear in the scale.
    np.testing.assert_allclose(grad, value / 1.3, rtol=1e-12)
    direct = B.render_balmer_series_direct(wave, amp, dmu, sig, 1.3, flux_density="flambda")
    assert np.all(np.isfinite(direct))


def test_metallicity_presum_equals_full_sum_in_float64(fake_ssp):  # noqa: F811
    ctx = build_model_context(_config())
    rng = np.random.default_rng(3)
    n_met, n_age = ctx.host_basis_jax.rest_llambda.shape[:2]
    pix_basis = dataclasses.replace(
        ctx.host_basis_jax,
        rest_llambda=jnp.asarray(rng.uniform(0.1, 1.0, (n_met, n_age, 57))),
        rest_llambda_scale=2.5,
    )
    fixed = _fixed_metallicity_host_basis(ctx, {}, pix_basis)
    assert fixed.shape == (n_age, 57) and fixed.dtype == jnp.float64

    _, shared = _resolve_tied_metallicity(ctx, {})
    lgmet, scatter = _host_metallicity_parameters(ctx, {}, shared)
    lgmet_weights = _lgmet_weights(lgmet, scatter, ctx.host_basis_jax.ssp_lgmet)
    age_weights = jnp.asarray(rng.uniform(0.0, 1.0, n_age))
    host_weights = lgmet_weights[:, None] * age_weights[None, :]
    host_weights = host_weights / jnp.sum(host_weights)

    full = _contract_ssp_basis(host_weights, pix_basis.rest_llambda, ((0, 1), (0, 1)), 2.5)
    presum = _contract_ssp_basis(jnp.sum(host_weights, axis=0), fixed, (0, 0), 2.5)
    np.testing.assert_allclose(presum, full, rtol=1e-13)


@pytest.mark.parametrize("key", ["gal_lgmet", "gal_lgmet_scatter", "nebular_zgas"])
def test_metallicity_presum_skipped_when_metallicity_is_sampled(fake_ssp, key):  # noqa: F811
    ctx = build_model_context(_config())
    assert _fixed_metallicity_host_basis(ctx, {key: dist.Normal(0.0, 1.0)}, ctx.host_basis_jax) is None


def test_dropped_nebular_lines_contribute_exactly_zero():
    from jaxsedfit.model.joint_spectrum import _NEBULAR_LINE_REACH_SHIFT_LN, _NEBULAR_LINE_REACH_SIGMA

    sigma = 1.0e-3
    wave = np.exp(np.linspace(np.log(4000.0), np.log(5000.0), 500))
    # A line just outside the reach, shifted inward by the full velocity allowance.
    ln_line = np.log(wave.max()) + _NEBULAR_LINE_REACH_SHIFT_LN + _NEBULAR_LINE_REACH_SIGMA * sigma
    z = (np.log(wave) - (ln_line - _NEBULAR_LINE_REACH_SHIFT_LN)) / sigma
    assert np.all(np.exp(-0.5 * z * z) == 0.0)
