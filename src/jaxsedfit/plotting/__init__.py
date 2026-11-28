"""Plotting: SED fits (``sed``), spectral fits (``spectral``) and the matplotlib style (``style``).

``jaxsedfit.plotting`` used to be the single module now at ``jaxsedfit.plotting.sed``.
Its names resolve lazily from there, so ``from jaxsedfit.plotting import plot_fit_sed``
keeps working. Patch plotting functions in ``jaxsedfit.plotting.sed``.
"""

from __future__ import annotations

import importlib

_LEGACY_SED_NAMES = frozenset({
    "Any",
    "Mapping",
    "PLOT_COLORS",
    "Path",
    "_COMPONENT_STYLE",
    "_CORNER_ONE_SIGMA_QUANTILES",
    "_CORNER_SIGMA_LEVELS",
    "_STANDARDIZED_RESIDUAL_LABEL",
    "_bridged_jaxsedfit_agn_lines",
    "_finite_scalar_sample_array",
    "_grouped_trace_samples",
    "_has_dynamic_range",
    "_labels_for_params",
    "_median_effective_variance",
    "_median_site",
    "_place_overlapping_band_annotations",
    "_posterior_samples",
    "_sample_matrix",
    "_select_corner_params",
    "_select_scalar_params",
    "_site_sum",
    "_standardized_residuals",
    "_to_display_flux_density",
    "_truths_for_params",
    "np",
    "plot_corner",
    "plot_fit_sed",
    "plot_trace",
    "plt",
    "use_style",
})


def __getattr__(name):
    if name in _LEGACY_SED_NAMES:
        return getattr(importlib.import_module(f"{__name__}.sed"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _LEGACY_SED_NAMES)
