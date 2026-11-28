"""Small JAX helpers for the SED model."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def _np_to_jnp(x):
    """Convert an array-like object to a float64 JAX array.

    Parameters
    ----------
    x : array_like
        Values to convert to a float64 array. JAX arrays (including tracers,
        e.g. per-object context arrays under ``jax.vmap``) pass through.
    """
    if isinstance(x, jax.Array):
        return jnp.asarray(x, dtype=jnp.float64)
    return jnp.asarray(np.asarray(x, dtype=np.float64))


def _bool_to_jnp(x):
    """Convert an array-like object to a boolean JAX array.

    Parameters
    ----------
    x : array_like
        Values to convert to a boolean array. JAX arrays pass through.
    """
    if isinstance(x, jax.Array):
        return jnp.asarray(x, dtype=bool)
    return jnp.asarray(np.asarray(x, dtype=bool))


def _safe_log10(x):
    """Take log10 after clipping to a tiny positive floor.

    Parameters
    ----------
    x : float or jax.Array
        Positive values; clipped to [1e-30, 1e300] before log10.
    """
    return jnp.log10(jnp.clip(jnp.asarray(x, dtype=jnp.float64), 1.0e-30, 1.0e300))
