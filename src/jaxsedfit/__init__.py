"""jaxsedfit: Bayesian SED and spectrum fitting of AGN and their host galaxies in JAX.

The public API is re-exported here: the configuration classes (:class:`FitConfig` and
its parts), the single-object fitter :class:`JAXSEDFit`, :func:`fit_batch` for many
objects, results, plotting and simulation helpers.
"""

import os as _os

# NUTS's gradient callback (InferenceConfig.nuts_gradient_callback) deadlocks when
# XLA's CPU thread pool has a single thread, as in a one-CPU batch job: the callback
# blocks the only pool thread while its own computation waits for one. XLA sizes the
# pool from PJRT_NPROC, else NPROC, else the usable CPUs, when JAX first runs, so give it
# at least two threads unless PJRT_NPROC is set explicitly. On larger machines this is
# the size XLA would pick anyway.
if "PJRT_NPROC" not in _os.environ:
    try:
        _cpus = len(_os.sched_getaffinity(0))
    except AttributeError:  # macOS and Windows
        _cpus = _os.cpu_count() or 1
    try:
        _cpus = int(_os.environ.get("NPROC", _cpus))
    except ValueError:
        pass
    _os.environ["PJRT_NPROC"] = str(max(2, _cpus))

import jax as _jax

# The model needs float64 throughout (fluxes span tens of orders of magnitude). It
# used to be switched on as a side effect of importing jaxns (and some dsps
# versions), which is now an optional dependency.
_jax.config.update("jax_enable_x64", True)

# Old flat-layout module paths (jaxsedfit.spectral_model, jaxsedfit.core, ...) keep
# importing as the moved modules; see jaxsedfit._aliases.
from ._aliases import install as _install_aliases  # noqa: E402

_install_aliases()

from .config import (  # noqa: E402
    AGNConfig,
    EmissionLineTemplate,
    FeIITemplate,
    FilterCurve,
    FilterSet,
    FitConfig,
    GalaxyConfig,
    AGNPriorConfig,
    HostPriorConfig,
    InferenceConfig,
    LikelihoodConfig,
    LikelihoodPriorConfig,
    NebularConfig,
    NebularPriorConfig,
    Observation,
    OutputConfig,
    PhotometryData,
    PriorConfig,
    RedshiftPriorConfig,
    SpectroscopyData,
)

__all__ = [
    "AGNConfig",
    "BatchFitResult",
    "build_chimera_fit_config",
    "CHIMERA_FILTER_NAMES",
    "EmissionLineTemplate",
    "FeIITemplate",
    "FilterCurve",
    "FilterSet",
    "FitConfig",
    "FitResult",
    "fit_batch",
    "GalaxyConfig",
    "AGNPriorConfig",
    "HostPriorConfig",
    "HostBasisJax",
    "JAXSEDFit",
    "InferenceConfig",
    "LikelihoodConfig",
    "LikelihoodPriorConfig",
    "NebularConfig",
    "NebularPriorConfig",
    "Observation",
    "OutputConfig",
    "PhotometryData",
    "PredictionResult",
    "LineComponentResult",
    "LineDefinition",
    "LineGroupResult",
    "SpectralResult",
    "SpectrumConfig",
    "SpectrumObservationResult",
    "PriorConfig",
    "RedshiftPriorConfig",
    "SpectroscopyData",
    "CustomComponentSpec",
    "CustomLineComponentSpec",
    "SpectralComponentSpec",
    "make_custom_component",
    "make_custom_line_component",
    "make_template_component",
    "build_host_basis_jax",
    "build_host_state",
    "host_rest_on_basis",
    "load_from_samples",
    "load",
    "load_result",
    "load_filter_curve",
    "load_filter_curves",
    "plot_corner",
    "plot_fit_sed",
    "plot_trace",
    "style_path",
    "load_chimera_benchmark_dataset",
    "run_chimera_mass_benchmark",
    "select_chimera_subset",
    "SimulationResult",
    "make_simulator",
    "simulate",
    "simulation_config",
]


def __getattr__(name):
    """Lazily expose heavier public objects and helpers on first access.

    Parameters
    ----------
    name : str
        Attribute name requested from the package.
    """
    if name == "JAXSEDFit":
        from .fitting.core import JAXSEDFit

        return JAXSEDFit
    if name in {
        "CustomComponentSpec",
        "CustomLineComponentSpec",
        "SpectralComponentSpec",
        "LineDefinition",
        "make_custom_component",
        "make_custom_line_component",
        "make_template_component",
    }:
        from .spectral import api as _spectroscopy

        return getattr(_spectroscopy, name)
    if name in {"fit_batch", "BatchFitResult"}:
        from .fitting import batched as _batched

        return getattr(_batched, name)
    if name in {"FitResult", "PredictionResult"}:
        from .fitting import results as _results

        return getattr(_results, name)
    if name in {
        "LineComponentResult",
        "LineGroupResult",
        "SpectralResult",
        "SpectrumObservationResult",
    }:
        from .spectral import results as _spectral_results

        return getattr(_spectral_results, name)
    if name == "SpectrumConfig":
        from .spectral.contract import SpectrumConfig

        return SpectrumConfig
    if name in {"load_from_samples", "load"}:
        from .fitting.core import JAXSEDFit

        return JAXSEDFit.load
    if name == "load_result":
        from .fitting.core import JAXSEDFit

        return JAXSEDFit.load_result
    if name == "plot_fit_sed":
        from .plotting.sed import plot_fit_sed

        return plot_fit_sed
    if name == "plot_corner":
        from .plotting.sed import plot_corner

        return plot_corner
    if name == "plot_trace":
        from .plotting.sed import plot_trace

        return plot_trace
    if name == "style_path":
        from .plotting.style import style_path

        return style_path
    if name in {
        "CHIMERA_FILTER_NAMES",
        "build_chimera_fit_config",
        "load_chimera_benchmark_dataset",
        "run_chimera_mass_benchmark",
        "select_chimera_subset",
    }:
        from .validation import chimera as _benchmark

        return getattr(_benchmark, name)
    if name in {"HostBasisJax", "build_host_basis_jax", "build_host_state", "host_rest_on_basis"}:
        from .model import host as _host

        return getattr(_host, name)
    if name in {"load_filter_curve", "load_filter_curves"}:
        from .data import filters as _filters

        return getattr(_filters, name)
    if name in {"SimulationResult", "make_simulator", "simulate", "simulation_config"}:
        from . import simulation as _simulation

        return getattr(_simulation, name)
    raise AttributeError(name)
