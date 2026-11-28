"""Model-context construction (formerly ``jaxsedfit.preload``): data, templates and caches built once per object.

Submodules: ``build`` (``ModelContext``, ``build_model_context``), ``ssp``, ``templates``,
``nebular``, ``bandpasses``, ``igm``, ``spectral_data`` and ``util``. ``jaxsedfit.preload``
is an alias of this package.

Names of the former flat module resolve lazily from the submodule that now
defines them, so ``from jaxsedfit.context import <name>`` keeps working. Import
from the submodule in new code, and patch a function in the submodule that
calls it.
"""

from __future__ import annotations

import importlib

_LEGACY_NAMES = {
    # bandpasses
    "FixedLocalLineProjectionCacheJax": "bandpasses",
    "LoadedFilter": "bandpasses",
    "PackedFilterCurvesJax": "bandpasses",
    "PackedFilters": "bandpasses",
    "PackedFiltersJax": "bandpasses",
    "RedshiftProjectionCacheJax": "bandpasses",
    "UNIFORM_FILTER_GRID_MAX_POINTS": "bandpasses",
    "_FILTER_MAX_OUTSIDE_FRACTION": "bandpasses",
    "_FILTER_RESPONSE_CACHE": "bandpasses",
    "_FIXED_LOCAL_LINE_PROJECTION_CACHE": "bandpasses",
    "_REDSHIFT_PROJECTION_CACHE": "bandpasses",
    "_SFD_QUERY_CACHE": "bandpasses",
    "_attenuation_curve_np": "bandpasses",
    "_build_filter_projection_matrices_for_redshift": "bandpasses",
    "_build_fixed_filter_projection_matrices": "bandpasses",
    "_build_fixed_local_line_projection_cache_jax": "bandpasses",
    "_build_redshift_projection_cache_jax": "bandpasses",
    "_filter_response_cache_key": "bandpasses",
    "_get_sfd_query": "bandpasses",
    "_load_filter_responses": "bandpasses",
    "_mw_band_attenuation_factor": "bandpasses",
    "_mw_pixel_attenuation_factor": "bandpasses",
    "_pack_filter_curves_jax": "bandpasses",
    "_pack_loaded_filters": "bandpasses",
    "_pack_loaded_filters_jax": "bandpasses",
    "_prepare_loaded_filter": "bandpasses",
    "_uniform_filter_grids": "bandpasses",
    # build
    "ModelContext": "build",
    "build_model_context": "build",
    "clear_per_object_caches": "build",
    # igm
    "IGMCacheJax": "igm",
    "IGMRedshiftTableJax": "igm",
    "_build_fixed_igm_jax": "igm",
    "_build_igm_cache_jax": "igm",
    "_build_igm_redshift_table_jax": "igm",
    # nebular
    "FixedLocalNebularLineProjectionCacheJax": "nebular",
    "NebularRestTemplatesJax": "nebular",
    "NebularTemplatesJax": "nebular",
    "_FIXED_LOCAL_NEBULAR_LINE_PROJECTION_CACHE": "nebular",
    "_FIXED_NEBULAR_LINE_PROFILE_CACHE": "nebular",
    "_NEBULAR_REST_TEMPLATE_CACHE": "nebular",
    "_NEBULAR_TEMPLATE_CACHE": "nebular",
    "_build_fixed_local_nebular_line_projection_cache_jax": "nebular",
    "_build_fixed_nebular_line_profile": "nebular",
    "_build_nebular_rest_templates_jax": "nebular",
    "_flux_conserving_line_gaussians_np": "nebular",
    "_interp_grid_axis_np": "nebular",
    "_load_nebular_templates_jax": "nebular",
    "_trilinear_nebular_grid_np": "nebular",
    # spectral_data
    "C_KMS": "spectral_data",
    "GAP_SPACING_RATIO": "spectral_data",
    "LINE_COVERAGE_FWHM_KMS": "spectral_data",
    "LINE_COVERAGE_GRID_SIZE": "spectral_data",
    "SPEC_CAPTURE_LOG_R_GRID": "spectral_data",
    "_build_spectral_prior_config": "spectral_data",
    "_fix_line_table_amplitudes": "spectral_data",
    "_seeing_aperture_capture": "spectral_data",
    "spectral_aperture_capture_tables": "spectral_data",
    "spectral_coverage_rest": "spectral_data",
    "spectral_line_coverage_table": "spectral_data",
    "spectral_pixel_intervals": "spectral_data",
    "usable_spectral_pixels": "spectral_data",
    # ssp
    "HostBasis": "ssp",
    "HostBasisJax": "ssp",
    "SSPData": "ssp",
    "_HOST_BASIS_CACHE": "ssp",
    "_HOST_BASIS_CACHE_SIZE": "ssp",
    "_SSP_DATA_CACHE": "ssp",
    "_build_host_basis": "ssp",
    "_build_host_basis_jax": "ssp",
    "_empty_host_basis": "ssp",
    "_empty_host_basis_jax": "ssp",
    "_empty_ssp_data": "ssp",
    "_lnu_lsun_per_hz_to_llambda_w_per_a_np": "ssp",
    "_load_optional_ssp_surviving_mstar": "ssp",
    "_load_ssp_templates": "ssp",
    "_ssp_lyman_basis_np": "ssp",
    "_ssp_surviving_fraction": "ssp",
    "_surviving_fraction_for_imf": "ssp",
    "load_cached_ssp_data": "ssp",
    # templates
    "LoadedTemplates": "templates",
    "_DALE2014_CACHE": "templates",
    "_REST_TEMPLATE_CACHE": "templates",
    "_TEMPLATE_CACHE": "templates",
    "_build_rest_template_cache": "templates",
    "_load_templates": "templates",
    "_load_vendored_dale2014_templates": "templates",
    "_load_vendored_feii_template": "templates",
    "FEII_OPTICAL_BAND_A": "templates",
    "FEII_OPTICAL_BAND_MEAN": "templates",
    "_FEII_OPTICAL_PIECE_RANGE_A": "templates",
    "_VENDORED_FEII_CACHE": "templates",
    "_load_vendored_dl07_templates": "templates",
    # util
    "_array_content_key": "util",
    "_as_angstrom_values": "util",
    "_inline_wavelengths_to_angstrom": "util",
    "_redshift_projection_grid": "util",
    "_scalar_angstrom_value": "util",
    "_trapezoid_weights": "util",
    "_trapezoid_weights_axis1": "util",
}


def __getattr__(name):
    try:
        module = _LEGACY_NAMES[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    return getattr(importlib.import_module(f"{__name__}.{module}"), name)


def __dir__():
    return sorted(set(globals()) | set(_LEGACY_NAMES))
