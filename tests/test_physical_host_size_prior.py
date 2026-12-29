"""Planck18 angular-scale parity and sampled-redshift gradients."""

import jax
import numpy as np
import pytest
from astropy.cosmology import Planck18

from jaxsedfit.model.cosmology import _planck18_arcsec_per_kpc_jax


def test_planck18_proper_scale_matches_astropy():
    redshifts = np.geomspace(1.0e-6, 20.0, 50)
    actual = jax.jit(_planck18_arcsec_per_kpc_jax)(redshifts)
    expected = Planck18.arcsec_per_kpc_proper(redshifts).value
    np.testing.assert_allclose(actual, expected, rtol=1.0e-10)


@pytest.mark.parametrize("redshift", [0.01, 0.5, 1.0, 2.5, 6.0])
def test_planck18_sampled_redshift_gradient(redshift):
    step = 1.0e-5 * redshift
    actual = jax.grad(_planck18_arcsec_per_kpc_jax)(redshift)
    expected = (
        Planck18.arcsec_per_kpc_proper(redshift + step).value
        - Planck18.arcsec_per_kpc_proper(redshift - step).value
    ) / (2.0 * step)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-7, atol=1.0e-10)
