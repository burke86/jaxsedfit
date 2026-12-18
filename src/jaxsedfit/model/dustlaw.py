"""Continuous extension of the default reddening prior down to zero."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from numpyro.distributions import constraints

from .constants import GRAHSP_EBV_MIN, GRAHSP_EBV_MAX

_BREAK = np.log(GRAHSP_EBV_MIN)
_UPPER = np.log(GRAHSP_EBV_MAX)
_NORM = 1 + _UPPER - _BREAK


class ExtendedLogEBV(dist.Distribution):
    """Log E(B-V) with constant linear density below the usual lower bound.

    Above the break the linear density falls as 1/E. In log coordinates
    the Jacobian produces an exponential lower tail with mass 1/_NORM.
    """

    arg_constraints = {}
    support = constraints.less_than(float(_UPPER))

    def sample(self, key, sample_shape=()):
        # Avoid evaluating log(0) even for a zero-valued uniform draw.
        u = jax.random.uniform(key, shape=sample_shape)
        u = jnp.maximum(u, jnp.finfo(u.dtype).tiny) * _NORM
        return _BREAK + jnp.where(u < 1, jnp.log(u), u - 1)

    def log_prob(self, value):
        log_density = jnp.minimum(value - _BREAK, 0.0) - np.log(_NORM)
        return jnp.where(value < _UPPER, log_density, -jnp.inf)
