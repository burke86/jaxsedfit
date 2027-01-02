"""Line projections through narrow features and truncated passbands."""

from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxsedfit.context.bandpasses import _pack_filter_curves_jax
from jaxsedfit.model.photometry import (
    _packed_filter_transmission,
    _project_fixed_cached_local_line_filters,
    _project_fixed_cached_local_nebular_line_filters,
    _project_integrated_local_line_filters,
)

jax.config.update("jax_enable_x64", True)


def _curves(native):
    # A sharp triangular peak, and a shorter, truncated filter with nonzero endpoints.
    filters = []
    for n in (9, 6):
        wave = 18130.0 + 10.0 * (np.arange(n) - 4)
        trans = np.maximum(1.0 - np.abs(wave - 18130.0) / 10.0, 0.0) if n == 9 else np.linspace(0.4, 0.8, n)
        filters.append(SimpleNamespace(wave=wave, native_transmission=trans))
    curves = _pack_filter_curves_jax(filters)
    return replace(curves, uniform_transmission=None) if native else curves


@pytest.mark.parametrize("native", [False, True])
def test_smoothed_filters_preserve_bounds_area_and_linear_segments(native):
    curves = _curves(native)
    x = np.linspace(18080.0, 18180.0, 16001)
    y = np.asarray(jax.jit(lambda w: _packed_filter_transmission(curves, w))(x))
    assert np.min(y) >= -1e-14
    np.testing.assert_array_less(y.max(axis=1), np.asarray(curves.transmission).max(axis=1) + 1e-14)
    np.testing.assert_allclose(np.trapezoid(y, x, axis=1), curves.denom, atol=1e-11, rtol=0)
    for values, wave, trans, valid in zip(y, curves.wave, curves.transmission, curves.valid_mask):
        linear = np.interp(x, wave[valid], trans[valid], left=0.0, right=0.0)
        away = np.abs((x - 18130.0 + 5.0) % 10.0 - 5.0) > 1.25
        np.testing.assert_allclose(values[away], linear[away], atol=1e-14)
    # An isolated unit-height spike is the most severe interior corner.
    np.testing.assert_allclose(y[0].max(), 1.0 - 1.0 / 24.0, atol=1e-13)
    deriv = jax.jit(jax.vmap(jax.jacfwd(lambda w: _packed_filter_transmission(curves, w))))
    knots = np.arange(18090.0, 18171.0, 10.0)
    np.testing.assert_allclose(deriv(knots - 1e-7), deriv(knots + 1e-7), atol=3e-7)


def test_width_derivatives_across_h_band_knot():
    curves = _curves(False)
    context = SimpleNamespace(
        rest_wave_jax=jnp.linspace(1000.0, 25000.0, 256),
        packed_filter_curves_jax=curves,
        filter_effective_wavelength_jax=jnp.full(2, 18130.0),
    )
    center = 18100.0
    # Force the +0.75 FWHM quadrature node through 18130 Angstrom.
    width = (18130.0 - center) * 299792.458 / (0.75 * center)

    def projection(w):
        return _project_integrated_local_line_filters(
            context, jnp.array([center]), jnp.array([1e33]), w, 0.0, 0.0, 1e25,
            jnp.ones_like(context.rest_wave_jax),
        )[0]

    grad = jax.jit(jax.grad(projection))
    hess = jax.jit(jax.hessian(projection))
    assert hess(width) < 0
    for step in (-1e-6, 1e-6):
        np.testing.assert_allclose(grad(width + step), grad(width), atol=1e-10)
        np.testing.assert_allclose(hess(width + step), hess(width), rtol=1e-6)
    fd = (grad(width + 1e-4) - grad(width - 1e-4)) / 2e-4
    np.testing.assert_allclose(hess(width), fd, rtol=5e-6)


def test_irregular_native_filter_ignores_padding():
    curves = _curves(True)
    irregular = replace(curves, wave=curves.wave.at[1, 2].add(3.0))
    padded = replace(irregular, wave=jnp.where(curves.valid_mask, irregular.wave, 0.0))
    x = jnp.linspace(18080.0, 18180.0, 16001)
    y = _packed_filter_transmission(padded, x)
    np.testing.assert_allclose(y, _packed_filter_transmission(irregular, x), atol=1e-14)
    np.testing.assert_allclose(np.trapezoid(y[1], x), np.trapezoid(curves.transmission[1, :6], irregular.wave[1, :6]), atol=1e-11, rtol=0)


@pytest.mark.parametrize("project", [_project_fixed_cached_local_line_filters, _project_fixed_cached_local_nebular_line_filters])
def test_cached_projection_preserves_knots_bounds_and_gradients(project):
    grid = jnp.arange(6, dtype=jnp.float64)
    samples = jnp.array([0.2, 0.3, 0.7, 0.7, 0.0, 0.5])
    cache = SimpleNamespace(
        log_width_grid=grid,
        profile_norm=jnp.ones((6, 1, 1)),
        attenuation_curve=jnp.ones((6, 1, 1)),
        projection_weight=samples[:, None, None, None],
    )
    context = SimpleNamespace(
        fixed_local_line_projection_cache_jax=cache,
        fixed_local_nebular_line_projection_cache_jax=cache,
    )

    def value(log_width):
        return project(context, jnp.ones(1), jnp.exp(log_width), 0.0)[0]

    evaluate = jax.jit(jax.vmap(value))
    grad = jax.jit(jax.vmap(jax.grad(value)))
    np.testing.assert_allclose(evaluate(grid), samples, atol=1e-14)
    np.testing.assert_allclose(grad(grid - 1e-8), grad(grid + 1e-8), atol=1e-7)
    np.testing.assert_allclose(grad(grid)[jnp.array([0, -1])], 0.0, atol=1e-14)
    assert grad(grid)[1] > 0
    for idx in range(len(samples) - 1):
        y = evaluate(jnp.linspace(grid[idx], grid[idx + 1], 51))
        assert y.min() >= min(samples[idx], samples[idx + 1]) - 1e-14
        assert y.max() <= max(samples[idx], samples[idx + 1]) + 1e-14
