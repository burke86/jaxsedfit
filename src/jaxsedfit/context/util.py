"""Array keys, unit conversions and quadrature weights for the context builders."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from astropy import units as u

from ..config import FitConfig


def _array_content_key(values: Any) -> tuple[str, str] | None:
    """Return a content hash for cache keys; ``id()`` is unsafe because ids are reused.

    Parameters
    ----------
    values : object
        Array-like, optionally an astropy Quantity, or None.
    """
    if values is None:
        return None
    unit = str(getattr(values, "unit", ""))
    raw = np.ascontiguousarray(np.asarray(getattr(values, "value", values), dtype=float))
    digest = hashlib.sha1(raw.tobytes())
    digest.update(str(raw.shape).encode())
    return unit, digest.hexdigest()


def _as_angstrom_values(values) -> np.ndarray:
    """Convert wavelength-like values to a float Angstrom array.


    Parameters
    ----------
    values : array_like or astropy.units.Quantity
        Wavelengths; plain numbers are assumed to already be Angstrom.
    """
    if hasattr(values, "to_value"):
        return np.asarray(values.to_value(u.AA), dtype=float)
    return np.asarray(values, dtype=float)


def _scalar_angstrom_value(value) -> float:
    """Convert one wavelength-like scalar to Angstrom units.

    Parameters
    ----------
    value : float or astropy.units.Quantity
        Wavelength; a plain number is assumed to already be Angstrom.
    """
    if hasattr(value, "to_value"):
        return float(value.to_value(u.AA))
    return float(value)


def _inline_wavelengths_to_angstrom(values, wavelength_unit: str | None, label: str) -> np.ndarray:
    """Convert explicitly unit-tagged inline template wavelengths to Angstrom."""
    aliases = {
        "angstrom": u.AA,
        "angstroms": u.AA,
        "aa": u.AA,
        "a": u.AA,
        "nm": u.nm,
        "nanometer": u.nm,
        "nanometers": u.nm,
        "um": u.um,
        "micron": u.um,
        "microns": u.um,
    }
    unit_key = str(wavelength_unit).strip().lower()
    try:
        unit = aliases[unit_key]
    except KeyError as exc:
        raise ValueError(f"{label}.wavelength_unit must be one of: angstrom, nm, micron.") from exc
    return np.asarray((np.asarray(values, dtype=float) * unit).to_value(u.AA), dtype=float)


def _trapezoid_weights(x: np.ndarray) -> np.ndarray:
    """Return linear weights equivalent to ``np.trapezoid(y, x)``.


    Parameters
    ----------
    x : numpy.ndarray
        1D sample coordinates, shape (n,).
    """
    x = np.asarray(x, dtype=float)
    weights = np.zeros_like(x, dtype=float)
    if x.size < 2:
        return weights
    dx = np.diff(x)
    weights[:-1] += 0.5 * dx
    weights[1:] += 0.5 * dx
    return weights


def _redshift_projection_grid(cfg: FitConfig) -> np.ndarray:
    """Return the redshift grid used for cached photometric projection.

    Parameters
    ----------
    cfg : FitConfig
        Fit configuration supplying the redshift prior/estimate and grid settings.
    """
    n_grid = max(int(cfg.likelihood.redshift_projection_n_grid), 2)
    redshift_pdf = cfg.prior_config.to_mapping().get("redshift_pdf")
    if redshift_pdf is not None:
        z_grid = np.asarray(redshift_pdf["z_grid"], dtype=float)
        low = float(z_grid[0])
        high = float(z_grid[-1])
    else:
        sigma = max(float(cfg.observation.redshift_err), 1.0e-3)
        width = max(float(cfg.likelihood.redshift_projection_sigma), 1.0) * sigma
        low = max(1.0e-8, float(cfg.observation.redshift) - width)
        high = max(low + 1.0e-6, float(cfg.observation.redshift) + width)
    return np.linspace(low, high, n_grid, dtype=float)


def _trapezoid_weights_axis1(x: np.ndarray) -> np.ndarray:
    """Return trapezoid weights for each row of a 2D coordinate array.

    Parameters
    ----------
    x : numpy.ndarray
        2D coordinates, shape (n_rows, n); weights are computed along axis 1.
    """
    x = np.asarray(x, dtype=float)
    weights = np.zeros_like(x, dtype=float)
    if x.shape[1] == 1:
        return weights
    dx = np.diff(x, axis=1)
    weights[:, 0] = 0.5 * dx[:, 0]
    weights[:, -1] = 0.5 * dx[:, -1]
    if x.shape[1] > 2:
        weights[:, 1:-1] = 0.5 * (dx[:, :-1] + dx[:, 1:])
    return weights
