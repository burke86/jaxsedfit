"""The single-object fitter :class:`JAXSEDFit`.

It builds the model context from a :class:`~jaxsedfit.config.FitConfig`, runs MAP,
Laplace, SVI, NUTS or nested-sampling inference, computes posterior predictive
products, and saves, loads and plots fits.
"""

from __future__ import annotations

import gc
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.handlers import (
    reparam as reparam_handler,
    seed as seed_handler,
    substitute as substitute_handler,
    trace as trace_handler,
)
from numpyro.infer import (
    MCMC,
    NUTS,
    Predictive,
    SVI,
    Trace_ELBO,
    init_to_uniform,
    init_to_value,
)
from numpyro.infer.autoguide import AutoDelta
from numpyro.infer.hmc import hmc
from numpyro.infer.util import initialize_model
from numpyro.infer.reparam import Reparam
from numpyro.diagnostics import print_summary as print_diagnostics_summary

from .approximate import _draw_from_hessian, gaussian_vi, latent_sites, linearized_values, site_transforms
from ..config import FitConfig, fit_config_from_mapping, serialize_config
from .inference import nuts_metric_diagnostics, nuts_transition_diagnostics
from ..model.sed import grahsp_photometric_model
from ..context.build import ModelContext, build_model_context
from .results import FitResult, _FitState, median_mapping
from ..spectral.results import SpectralSites


def _uses_spectral_feature_reparameterization(config: FitConfig) -> bool:
    """Return whether active detailed spectral features need NUTS pivots."""
    return bool(
        config.inference.reparameterize_spectral_features
        and config.spectroscopy is not None
        and bool(config.spectroscopy_list)
        and (
            config.agn.fit_feii
            or config.agn.fit_balmer_continuum
        )
    )


def _scoped_auxiliary_names(site_name: str, auxiliary_name: str) -> tuple[str, str]:
    """Return public and local auxiliary names for NumPyro scope handlers."""
    site_name = str(site_name)
    auxiliary_name = str(auxiliary_name)
    if "/" not in site_name:
        return auxiliary_name, auxiliary_name
    scope_prefix = site_name.rsplit("/", 1)[0]
    local_name = auxiliary_name.rsplit("/", 1)[-1]
    public_name = (
        auxiliary_name
        if "/" in auxiliary_name
        else f"{scope_prefix}/{auxiliary_name}"
    )
    return public_name, local_name


class _AdditivePivotReparam(Reparam):
    """Sample ``value + offset`` while retaining the physical site value."""

    def __init__(self, offset, auxiliary_name: str, sampling_name: str | None = None):
        self.offset = offset
        self.auxiliary_name = str(auxiliary_name)
        self.sampling_name = str(
            self.auxiliary_name if sampling_name is None else sampling_name
        )

    def __call__(self, name, fn, obs):
        if obs is not None:
            raise ValueError("Additive pivot reparameterization requires a latent site.")
        shifted = dist.TransformedDistribution(
            fn,
            dist.transforms.AffineTransform(self.offset, 1.0),
        )
        pivot_value = numpyro.sample(self.sampling_name, shifted)
        return None, pivot_value - self.offset

    def transform_initial_value(self, fn, value):
        """Map a physical initial value into the auxiliary coordinate."""
        del fn
        return jnp.asarray(value) + jnp.asarray(self.offset)


def _nuts_geometry_reparam_config(
    site,
    *,
    reparameterize_additive_pivots: bool = True,
    reparameterize_spectral_features: bool = True,
):
    """Resolve model-provided exact NUTS coordinate transformations."""
    metadata = (site.get("infer") or {}).get("jaxsedfit_additive_pivot")
    if metadata is not None and reparameterize_additive_pivots:
        auxiliary_name, sampling_name = _scoped_auxiliary_names(
            site["name"],
            metadata["auxiliary_name"],
        )
        return _AdditivePivotReparam(
            metadata["offset"],
            auxiliary_name,
            sampling_name,
        )
    if reparameterize_spectral_features:
        feature_metadata = (site.get("infer") or {}).get(
            "spectral_normal_lognormal_standardization"
        )
        if feature_metadata is not None:
            from ..spectral.api import normal_lognormal_standardization_reparam

            return normal_lognormal_standardization_reparam(site)
    return None


def _prepare_nuts_reparameterization(
    model,
    init_values,
    rng_seed: int,
    *,
    reparameterize_additive_pivots: bool = True,
    reparameterize_spectral_features: bool = True,
):
    """Wrap the model and map physical initial values to NUTS coordinates."""
    def reparam_config(site):
        return _nuts_geometry_reparam_config(
            site,
            reparameterize_additive_pivots=reparameterize_additive_pivots,
            reparameterize_spectral_features=(
                reparameterize_spectral_features
            ),
        )

    wrapped_model = reparam_handler(model, config=reparam_config)
    substituted = (
        substitute_handler(model, data=init_values)
        if init_values
        else model
    )
    model_trace = trace_handler(
        seed_handler(substituted, jax.random.PRNGKey(int(rng_seed)))
    ).get_trace()
    transformed_init = None if init_values is None else dict(init_values)
    replacements = {}
    for name, site in model_trace.items():
        if site.get("type") != "sample":
            continue
        reparameterizer = reparam_config(site)
        if reparameterizer is None:
            continue
        auxiliary_name = reparameterizer.auxiliary_name
        replacements[name] = auxiliary_name
        if transformed_init is not None and name in transformed_init:
            transformed_init[auxiliary_name] = np.asarray(
                reparameterizer.transform_initial_value(
                    site["fn"],
                    site["value"],
                )
            )
            transformed_init.pop(name, None)
    return wrapped_model, transformed_init, replacements


def _remap_dense_mass_sites(value, replacements):
    """Translate physical site names in explicit blocks to NUTS coordinates."""
    if not isinstance(value, (list, tuple)) or isinstance(value, str):
        return value
    if not all(isinstance(block, (list, tuple)) for block in value):
        return value

    remapped = []
    assigned = set()
    for block in value:
        mapped = tuple(replacements.get(str(name), str(name)) for name in block)
        if len(mapped) != len(set(mapped)) or any(name in assigned for name in mapped):
            raise ValueError(
                "Explicit dense-mass blocks contain duplicate sites after "
                "NUTS reparameterization."
            )
        remapped.append(mapped)
        assigned.update(mapped)
    return remapped


def _physical_nuts_samples(mcmc, replacements, *, group_by_chain):
    """Return sampler draws under scientific names, hiding auxiliary pivots."""
    samples = (
        mcmc.get_samples(group_by_chain=True)
        if group_by_chain
        else mcmc.get_samples()
    )
    auxiliary_names = set(replacements.values())
    return {
        name: value
        for name, value in samples.items()
        if name not in auxiliary_names
    }


def _print_physical_nuts_summary(mcmc, replacements):
    """Print NumPyro diagnostics while replacing internal pivot coordinates."""
    if not replacements:
        mcmc.print_summary()
        return

    grouped_samples = mcmc.get_samples(group_by_chain=True)
    state_values = getattr(getattr(mcmc, "last_state", None), "z", {})
    latent_names = set(state_values) if isinstance(state_values, Mapping) else set()
    for physical_name, auxiliary_name in replacements.items():
        latent_names.discard(auxiliary_name)
        latent_names.add(physical_name)
    physical_samples = {
        name: value
        for name, value in grouped_samples.items()
        if name in latent_names
    }
    print_diagnostics_summary(physical_samples, group_by_chain=True)
    extra_fields = mcmc.get_extra_fields()
    if "diverging" in extra_fields:
        print(
            "Number of divergences: {}".format(
                int(np.asarray(extra_fields["diverging"]).sum())
            )
        )


def _run_svi_steps(svi, rng_key, num_steps, *, progress_bar=False, updates):
    """Run ``num_steps`` SVI updates from a Python loop over one jit-compiled step.

    ``SVI.run(progress_bar=False)`` puts all the steps inside one ``lax.scan``. XLA then
    compiles the model's gradient inside that loop, which for joint fits takes several
    times the time and memory of compiling one step. The per-step dispatch overhead here
    is small next to the gradient. Returns a NumPyro ``SVIRunResult``.
    """
    from numpyro.infer.svi import SVIRunResult

    svi_state = svi.init(rng_key)
    # AutoDelta initialization changes the initial state, not the update.
    # Reuse the compiled update only within this fit and this model stage.
    if svi.model not in updates:
        updates[svi.model] = jax.jit(svi.update)
    update = updates[svi.model]
    losses = []
    steps = range(int(num_steps))
    if progress_bar:
        from tqdm.auto import trange

        steps = trange(int(num_steps))
    for _ in steps:
        svi_state, loss = update(svi_state)
        losses.append(loss)
    losses = jnp.stack(losses) if losses else jnp.zeros((0,))
    return SVIRunResult(svi.get_params(svi_state), svi_state, losses)


def _callback_potential(potential_fn, example_params):
    """Return ``potential_fn`` with its value and gradient from one pre-compiled call.

    NUTS evaluates the gradient inside its tree-building loops, and XLA compiles a large
    model gradient there far more slowly and with far more memory than on its own. The
    returned function hands the loops an opaque host callback instead: the callback runs
    a separately compiled ``value_and_grad`` of ``potential_fn``, and a custom VJP
    returns its gradient, so one call gives both. ``example_params`` fixes the parameter
    pytree's shapes and dtypes.
    """
    value_and_grad = jax.jit(jax.value_and_grad(potential_fn))
    result_shapes = (
        jax.ShapeDtypeStruct((), jnp.result_type(float)),
        jax.tree.map(lambda x: jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)), example_params),
    )

    def _host(params):
        value, grad = value_and_grad(params)
        return np.asarray(value), jax.tree.map(np.asarray, grad)

    def _value_and_grad(params):
        return jax.pure_callback(_host, result_shapes, params, vmap_method="sequential")

    @jax.custom_vjp
    def potential(params):
        return _value_and_grad(params)[0]

    def _forward(params):
        return _value_and_grad(params)

    def _backward(grad, cotangent):
        return (jax.tree.map(lambda g: cotangent * g, grad),)

    potential.defvjp(_forward, _backward)
    return potential


def _use_callback_gradient(kernel, rng_key, init_strategy):
    """Make NUTS ``kernel`` integrate with the model's potential from ``_callback_potential``.

    Only the integrator's potential changes: the kernel keeps its model, so NumPyro still
    initializes each chain, splits the random keys and structures the mass matrix exactly
    as it would without the callback.
    """
    model_info = initialize_model(rng_key, kernel.model, init_strategy=init_strategy)
    potential = _callback_potential(model_info.potential_fn, model_info.param_info.z)
    kernel._init_fn, kernel._sample_fn = hmc(
        potential_fn=potential,
        kinetic_fn=kernel._kinetic_fn,
        algo=kernel._algo,
    )


def _defer_nuts_postprocessing(kernel):
    """Make ``kernel``'s compiled sampling loop collect only unconstrained latent values.

    NumPyro otherwise runs the whole model at every draw inside the compiled loop to
    constrain the values and record the deterministic sites, which makes that loop much
    slower to compile and more memory-hungry. Returns a function that gives NumPyro's
    post-processing for the draws afterwards (see ``_postprocess_nuts_draws``), or None
    if ``kernel`` has no ``postprocess_fn``.
    """
    original = getattr(kernel, "postprocess_fn", None)
    if original is None:
        return None
    kernel.postprocess_fn = lambda args, kwargs: (lambda z, *_args, **_kwargs: z)
    return original


def _postprocess_nuts_draws(mcmc, constrain_fn, chunk_size=50):
    """Constrain the collected draws of ``mcmc`` in place, in jit-compiled chunks.

    The draws of all chains are flattened and processed ``chunk_size`` at a time with one
    compiled, vectorized ``constrain_fn`` (the last chunk is padded), then written back
    so ``mcmc.get_samples()`` returns the same values as NumPyro's in-loop processing.
    """
    field = mcmc._sample_field
    grouped = mcmc._states[field]
    leaves = jax.tree.leaves(grouped)
    if not leaves:
        return
    num_chains, num_draws = leaves[0].shape[:2]
    total = num_chains * num_draws
    flat = jax.tree.map(lambda x: np.asarray(x).reshape((total,) + x.shape[2:]), grouped)
    chunk_size = int(max(1, min(chunk_size, total)))
    process = jax.jit(jax.vmap(constrain_fn))
    pieces = []
    for start in range(0, total, chunk_size):
        stop = min(start + chunk_size, total)
        chunk = jax.tree.map(
            lambda x: np.concatenate([x[start:stop], np.repeat(x[stop - 1 : stop], chunk_size - (stop - start), axis=0)]),
            flat,
        )
        out = process(chunk)
        pieces.append(jax.tree.map(lambda x: np.asarray(x)[: stop - start], out))
    processed = jax.tree.map(lambda *xs: np.concatenate(xs).reshape((num_chains, num_draws) + xs[0].shape[1:]), *pieces)
    mcmc._states = {**mcmc._states, field: processed}
    mcmc._states_flat = None


def _joint_dense_mass_blocks(
    latent_values: Mapping[str, Any],
    context: ModelContext | None = None,
) -> list[tuple[str, ...]]:
    """Build non-overlapping dense NUTS blocks from active latent sites.

    The input normally comes from the MAP guide, so custom prior choices that
    switch between a value and its log parameterization are handled without
    hard-coding the active variant.  Spectral groups are absent naturally for
    SED-only fits.
    """
    names = set(latent_values)
    assigned: set[str] = set()
    blocks: list[tuple[str, ...]] = []

    def add_group(candidates) -> None:
        group = tuple(
            sorted(
                name
                for name in names
                if name not in assigned and candidates(name)
            )
        )
        if not group:
            return

        # A single vector-valued site can still benefit from an internal dense
        # matrix; scalar singleton blocks are equivalent to diagonal adaptation.
        value = np.asarray(latent_values[group[0]])
        if len(group) > 1 or value.size > 1:
            blocks.append(group)
        assigned.update(group)

    # Reuse the native line-complex geometry exactly. Its block builder
    # understands which amplitudes and centroids must accompany ordered-width
    # coordinates. Prefix its site names for the embedded joint model.
    if context is not None and context.spectral_prior_config is not None:
        cfg = context.fit_config
        spectral_cfg = cfg.agn
        if bool(spectral_cfg.fit_lines) and bool(spectral_cfg.tied_lines):
            from ..spectral.api import (
                SpectralComponentConfig,
                build_joint_tied_line_meta,
                line_complex_dense_mass_blocks,
            )
            from ..model.joint_spectrum import _fixed_spectral_line_coverage_rest

            component_cfg = SpectralComponentConfig(
                use_lines=True,
                tied_lines=True,
                line_table=spectral_cfg.line_table,
                line_prior_config=context.spectral_prior_config,
                line_coverage_rest=_fixed_spectral_line_coverage_rest(context, cfg),
                include_elg_narrow_lines=bool(spectral_cfg.include_elg_narrow_lines),
                include_high_ionization_lines=bool(spectral_cfg.include_high_ionization_lines),
            )
            tied_line_meta = build_joint_tied_line_meta(component_cfg)
            if tied_line_meta is not None:
                native_blocks = line_complex_dense_mass_blocks(
                    tied_line_meta,
                    standardized_amplitudes=True,
                )
                for native_block in native_blocks:
                    block = tuple(
                        f"spectral_{site}"
                        for site in native_block
                        if f"spectral_{site}" in names and f"spectral_{site}" not in assigned
                    )
                    if block:
                        value = np.asarray(latent_values[block[0]])
                        if len(block) > 1 or value.size > 1:
                            blocks.append(block)
                        assigned.update(block)
    # Group any active line sites not known to the native geometry helper
    # (for example, a newer custom coordinate) instead of silently leaving
    # them diagonal. When no native metadata was available this also supplies
    # the complete fallback block.
    add_group(lambda name: name.startswith("spectral_line_"))
    add_group(lambda name: name.startswith(("spectral_feii_", "spectral_balmer_")))

    # Joint-only astrophysical normalization geometry. Torus coordinates stay
    # with the optical AGN/host mixture so the metric can learn the important
    # ``AGN amplitude * covering fraction`` ridge. Keep the instrumental
    # spectrum scale out of this block: its exact continuum-pivot coordinate
    # is already close to orthogonal and has a much tighter calibration prior.
    joint_normalization_names = {
        "redshift",
        "log_agn_amp", "pl_slope", "pl_bend_loc", "log_pl_bend_loc",
        "pl_bend_width", "log_pl_bend_width", "ebv_agn", "log_ebv_agn",
        "log_stellar_mass", "ebv_gal", "log_ebv_gal",
        "dust_alpha", "dust_umin",
        "log_host_capture_scale_arcsec", "host_capture_scale_arcsec",
        "spectral_continuum_tilt",
        "spectrum_agn_variability_z", "agn_variability_index",
        "fcov", "log_fcov", "si", "cool_lam", "log_cool_lam",
        "cool_width", "log_cool_width", "hot_lam", "log_hot_lam",
        "hot_width", "log_hot_width", "hot_fcov", "log_hot_fcov",
    }
    joint_candidates = lambda name: (
        name in joint_normalization_names
        or name.startswith(("log_sfh_", "u_", "gal_lgmet", "log_gal_lgmet"))
    )
    add_group(joint_candidates)

    native_feature_tokens = (
        "broad_lines_strength", "narrow_lines_strength", "line_width_kms",
        "feii_", "balmer_",
    )
    add_group(
        lambda name: not name.startswith("spectral_")
        and any(token in name for token in native_feature_tokens)
    )

    add_group(
        lambda name: name.startswith("nebular_")
        or name.startswith("log_nebular_")
    )

    add_group(
        lambda name: name
        in {"redshift", "gal_v_kms", "gal_sigma_kms", "log_gal_sigma_kms"}
    )
    add_group(lambda name: "systematics_width" in name)
    # AGN variability responsivities trade off against one another through the
    # shared per-spectrum amplitude.
    add_group(lambda name: name.startswith("agn_responsivity_"))
    return blocks


def _resolve_dense_mass_structure(
    value: Any,
    latent_values: Mapping[str, Any],
    context: ModelContext | None = None,
):
    """Resolve a user/config mass-matrix setting to NumPyro's representation."""
    if isinstance(value, str):
        normalized = value.strip().lower().replace("-", "_")
        if normalized in {"blocks", "block", "block_dense", "auto"}:
            return _joint_dense_mass_blocks(
                latent_values,
                context=context,
            )
        if normalized in {"dense", "full", "global"}:
            return True
        if normalized in {"diagonal", "diag", "none"}:
            return False
        raise ValueError(
            "dense_mass must be a boolean or one of 'blocks', 'dense', or 'diagonal'."
        )
    if isinstance(value, (list, tuple)):
        return value
    return bool(value)


def _trace_latent_values(model, rng_seed: int) -> dict[str, Any]:
    """Discover active unobserved sample sites when no MAP guide is available."""
    model_trace = trace_handler(seed_handler(model, jax.random.PRNGKey(rng_seed))).get_trace()
    return {
        name: site["value"]
        for name, site in model_trace.items()
        if site.get("type") == "sample" and not site.get("is_observed", False)
    }


def _get_nested_sampler_cls():
    """Resolve NumPyro's optional nested sampler lazily."""
    try:
        import jaxns  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            'Nested sampling (inference.method="ns") needs the optional jaxns dependency: '
            'pip install "jaxsedfit[ns]".'
        ) from exc
    from numpyro.contrib.nested_sampling import NestedSampler

    return NestedSampler


class JAXSEDFit:
    """High-level single-object fitting interface for jaxsedfit."""
    _POSTERIOR_BUNDLE_SUFFIX = ".h5"

    def __init__(self, config: FitConfig):
        """Initialize the fitter and build its static model context.

        Parameters
        ----------
        config : FitConfig
            Complete model, data, prior, inference, and output configuration
            for one fit.
        """
        self.config = config
        self.context: ModelContext = build_model_context(config)
        self._fit_state = _FitState()

    def _ensure_fit_state(self) -> _FitState:
        """Return the internal fit state, creating it for legacy/test objects."""
        state = self.__dict__.get("_fit_state")
        if state is None:
            state = _FitState()
            self.__dict__["_fit_state"] = state
        return state

    @property
    def map_result(self) -> dict[str, Any] | None:
        """Latest MAP inference payload mirrored from the internal fit state."""
        return self._ensure_fit_state().map_result

    @map_result.setter
    def map_result(self, value: dict[str, Any] | None) -> None:
        """Set the MAP payload and mark MAP as the active method.

        Parameters
        ----------
        value : mapping or None
            MAP inference payload to mirror into the internal fit state.
        """
        state = self._ensure_fit_state()
        state.map_result = value
        if value is not None:
            state.method = "map"

    @property
    def nuts_result(self) -> dict[str, Any] | None:
        """Latest NUTS inference payload mirrored from the internal fit state."""
        return self._ensure_fit_state().nuts_result

    @nuts_result.setter
    def nuts_result(self, value: dict[str, Any] | None) -> None:
        """Set the NUTS payload and mark NUTS as the active method.

        Parameters
        ----------
        value : mapping or None
            NUTS inference payload to mirror into the internal fit state.
        """
        state = self._ensure_fit_state()
        state.nuts_result = value
        if value is not None:
            state.method = "nuts"

    @property
    def ns_result(self) -> dict[str, Any] | None:
        """Latest nested-sampling payload mirrored from the internal fit state."""
        return self._ensure_fit_state().ns_result

    @ns_result.setter
    def ns_result(self, value: dict[str, Any] | None) -> None:
        """Set the nested-sampling payload and mark NS as the active method.

        Parameters
        ----------
        value : mapping or None
            Nested-sampling payload to mirror into the internal fit state.
        """
        state = self._ensure_fit_state()
        state.ns_result = value
        if value is not None:
            state.method = "ns"

    @property
    def approx_result(self) -> dict[str, Any] | None:
        """Diagnostics of the latest Laplace or SVI fit (None for other methods)."""
        return self._ensure_fit_state().approx_result

    @property
    def samples(self) -> dict[str, Any] | None:
        """Posterior samples mirrored from the internal fit state."""
        return self._ensure_fit_state().samples

    @samples.setter
    def samples(self, value: dict[str, Any] | None) -> None:
        """Set posterior samples and invalidate cached predictive outputs.

        Parameters
        ----------
        value : mapping or None
            Posterior sample mapping keyed by sample-site name.
        """
        state = self._ensure_fit_state()
        state.samples = value
        state.predictive = None
        state.predictive_cache = None

    @property
    def predictive(self) -> dict[str, Any] | None:
        """Posterior predictive outputs mirrored from the internal fit state."""
        return self._ensure_fit_state().predictive

    @predictive.setter
    def predictive(self, value: dict[str, Any] | None) -> None:
        """Set plot-kind predictive outputs and reseed the predictive cache.

        Parameters
        ----------
        value : mapping or None
            Posterior predictive arrays keyed by deterministic site name.
        """
        state = self._ensure_fit_state()
        state.predictive = value
        if value is None:
            state.predictive_cache = None
        else:
            return_sites = self._prediction_return_sites("plot")
            cache_key = self._prediction_cache_key("plot", None, return_sites)
            state.predictive_cache = {cache_key: value}

    @property
    def _plot_cache(self) -> dict[str, Any] | None:
        """Plot cache mirrored from the internal fit state."""
        return self._ensure_fit_state().plot_cache

    @_plot_cache.setter
    def _plot_cache(self, value: dict[str, Any] | None) -> None:
        """Set the cached plotting payloads on the internal fit state.

        Parameters
        ----------
        value : mapping or None
            Cached plotting payloads keyed by plot type.
        """
        self._ensure_fit_state().plot_cache = value

    @property
    def _saved_summary(self) -> Mapping[str, Any] | None:
        """Summary restored from a saved posterior bundle."""
        return self._ensure_fit_state().summary

    @_saved_summary.setter
    def _saved_summary(self, value: Mapping[str, Any] | None) -> None:
        """Set the summary restored from a saved posterior bundle.

        Parameters
        ----------
        value : mapping or None
            Summary statistics restored from a saved posterior bundle.
        """
        self._ensure_fit_state().summary = value

    @property
    def _loaded_posterior_path(self) -> Path | None:
        """Path restored from a saved posterior bundle."""
        return self._ensure_fit_state().path

    @_loaded_posterior_path.setter
    def _loaded_posterior_path(self, value: str | Path | None) -> None:
        """Set the path of the restored posterior bundle.

        Parameters
        ----------
        value : str, pathlib.Path, or None
            Path to a restored posterior bundle.
        """
        self._ensure_fit_state().path = None if value is None else Path(value)

    def _reset_fit_state(self) -> None:
        """Clear cached inference and predictive state."""
        self._fit_state = _FitState()

    def _model(self):
        """Return the bound NumPyro model for the current context."""
        return grahsp_photometric_model(self.context, include_components=False)

    def _continuum_init_model(self):
        """Return the MAP warm start with smooth features but no lines or BAL."""
        return grahsp_photometric_model(
            self.context,
            include_components=False,
            include_sed_agn_features=True,
            include_spectral_features=True,
            include_spectral_lines=False,
            include_spectral_bal=False,
        )

    @staticmethod
    def _prediction_kind(kind: str) -> str:
        """Normalize the prediction product set name.

        Parameters
        ----------
        kind : str
            Requested product set; ``"plot"``/``"photometry"`` or an alias
            (``"full"``, ``"all"``, ``"sed"``, ``"photo"``).
        """
        normalized = str(kind).lower()
        aliases = {"full": "plot", "all": "plot", "sed": "plot", "photo": "photometry"}
        normalized = aliases.get(normalized, normalized)
        if normalized not in {"plot", "photometry"}:
            raise ValueError("predict(kind=...) must be either 'plot' or 'photometry'.")
        return normalized

    def _prediction_return_sites(
        self,
        kind: str,
        extra_return_sites: Iterable[str] = (),
        required_return_sites: Iterable[str] = (),
    ) -> tuple[str, ...]:
        """Return the ordered, deduplicated sites for one prediction request."""
        sites = list(self._predictive_return_sites(kind))
        for argument_name, requested_sites in (
            ("extra_return_sites", extra_return_sites),
            ("required_return_sites", required_return_sites),
        ):
            if isinstance(requested_sites, (str, bytes)):
                raise TypeError(
                    f"{argument_name} must be an iterable of site-name strings, "
                    "not one string."
                )
            for site in requested_sites:
                if not isinstance(site, str) or not site.strip():
                    raise ValueError(
                        f"{argument_name} must contain nonempty site-name strings."
                    )
                sites.append(site)
        return tuple(dict.fromkeys(sites))

    @staticmethod
    def _prediction_cache_key(
        kind: str,
        max_draws: int | None,
        return_sites: Iterable[str],
    ) -> tuple[Any, ...]:
        """Return a cache identity including the complete prediction contract."""
        return (
            str(kind),
            None if max_draws is None else int(max_draws),
            tuple(sorted(set(return_sites))),
        )

    @staticmethod
    def _subset_prediction_samples(samples: Mapping[str, Any], max_draws: int | None) -> dict[str, Any]:
        """Return posterior samples optionally thinned along the leading draw axis.

        The kept draws are evenly spaced over the whole draw axis, so a limited
        prediction represents every chain (NUTS draws are stored chain after
        chain) rather than only the start of the first one. The selection is
        deterministic, so cached predictions stay reproducible.

        Parameters
        ----------
        samples : Mapping[str, Any]
            Posterior samples keyed by site name, draws on the leading axis.
        max_draws : int or None
            Maximum number of draws to keep (at least 1); None keeps all.
        """
        n = None if max_draws is None else max(int(max_draws), 1)
        total = max((int(np.shape(v)[0]) for v in samples.values() if np.ndim(v) > 0), default=None)
        if n is None or total is None or n >= total:
            return {key: np.asarray(value) for key, value in samples.items()}
        index = np.unique(np.round(np.linspace(0, total - 1, n)).astype(int))
        out: dict[str, Any] = {}
        for key, value in samples.items():
            arr = np.asarray(value)
            out[key] = arr if arr.ndim == 0 else arr[index]
        return out

    @staticmethod
    def _median_prediction_samples(samples: Mapping[str, Any]) -> dict[str, Any]:
        """Return one posterior draw built from per-site medians.

        Parameters
        ----------
        samples : Mapping[str, Any]
            Posterior samples keyed by site name, draws on the leading axis.
        """
        return {key: np.expand_dims(np.asarray(value), axis=0) for key, value in median_mapping(samples).items()}

    @staticmethod
    def _prediction_draw_count(samples: Mapping[str, Any]) -> int:
        """Return the common leading posterior-draw dimension."""
        draw_counts = {
            int(arr.shape[0])
            for value in samples.values()
            if (arr := np.asarray(value)).ndim > 0
        }
        if not draw_counts:
            raise ValueError("Posterior samples do not contain a draw dimension.")
        if len(draw_counts) != 1:
            raise ValueError(
                "Posterior sample sites must share one leading draw dimension; "
                f"received {sorted(draw_counts)}."
            )
        draw_count = draw_counts.pop()
        if draw_count < 1:
            raise ValueError("Posterior samples contain no draws.")
        return draw_count

    def _stream_predictive_draws(
        self,
        samples: Mapping[str, Any],
        *,
        kind: str,
        rng_key: Any,
        return_sites: Iterable[str] | None = None,
        center: Mapping[str, Any] | None = None,
    ) -> dict[str, np.ndarray]:
        """Evaluate posterior predictions one draw at a time.

        NumPyro maps a multi-draw ``Predictive`` call through a compiled
        ``lax.map``.  Large joint SED and spectrum models can require many
        gigabytes while compiling and executing that map even when its output
        is comparatively small.  Single-draw calls reuse one compiled model
        executable and bound peak memory to one model evaluation plus the
        returned host arrays.
        """
        photometry = getattr(self.config, "photometry", None)
        if photometry is not None and any(photometry.time_averaged_mask) and "s_mean" not in samples:
            raise ValueError(
                "The posterior lacks the time-averaged photometric width s_mean. "
                "Use saved predictive products or regenerate with the original fitted model."
            )
        draw_count = self._prediction_draw_count(samples)
        rng_keys = (
            (rng_key,)
            if draw_count == 1
            else tuple(jax.random.split(rng_key, draw_count))
        )
        include_components = kind == "plot"
        model = lambda: grahsp_photometric_model(
            self.context,
            include_components=include_components,
            force_component_fluxes=(kind == "photometry"),
        )
        if return_sites is None:
            return_sites = self._prediction_return_sites(kind)
        return_sites = tuple(return_sites)
        streamed: dict[str, np.ndarray] | None = None

        if center is not None:
            # Trace the first-order predictive model only once, keeping the
            # memory bound of the one-draw stream for long spectra.
            @jax.jit
            def predict_linear(key, center_point, draw):
                def evaluate(params):
                    batch = {k: v[None, ...] for k, v in params.items()}
                    values = Predictive(model, posterior_samples=batch, return_sites=return_sites)(key)
                    return {k: v[0] for k, v in values.items()}

                return linearized_values(evaluate, center_point, draw)

        for draw_index, draw_rng_key in enumerate(rng_keys):
            one_draw = {
                key: (
                    value
                    if (arr := np.asarray(value)).ndim == 0
                    else arr[draw_index : draw_index + 1]
                )
                for key, value in samples.items()
            }
            if center is None:
                prediction = Predictive(
                    model,
                    posterior_samples=one_draw,
                    return_sites=return_sites,
                )(draw_rng_key)
            else:
                prediction = predict_linear(draw_rng_key, center, one_draw)
            host_prediction = {key: np.asarray(value) for key, value in prediction.items()}

            if streamed is None:
                streamed = {}
                for key, value in host_prediction.items():
                    if value.ndim == 0 or value.shape[0] != 1:
                        raise ValueError(
                            "Single-draw Predictive outputs must have a leading "
                            f"dimension of one; site {key!r} has shape {value.shape}."
                        )
                    streamed[key] = np.empty(
                        (draw_count,) + value.shape[1:],
                        dtype=value.dtype,
                    )
            elif set(host_prediction) != set(streamed):
                raise ValueError(
                    "Predictive site names changed between posterior draws."
                )

            for key, value in host_prediction.items():
                expected_shape = (1,) + streamed[key].shape[1:]
                if value.shape != expected_shape:
                    raise ValueError(
                        f"Predictive site {key!r} changed shape between draws: "
                        f"expected {expected_shape}, received {value.shape}."
                    )
                streamed[key][draw_index] = value[0]

        return {} if streamed is None else streamed

    @staticmethod
    def _predictive_return_sites(kind: str) -> list[str]:
        """Return deterministic sites needed for a prediction product set.

        Parameters
        ----------
        kind : str
            Normalized product set, ``"plot"`` or ``"photometry"``.
        """
        photometry_sites = [
            "pred_fluxes",
            "variable_agn_fluxes",
            "constant_agn_fluxes",
            "variability_component_fluxes",
            SpectralSites.MODEL_FLUX,
            SpectralSites.CONTINUUM_FLUX,
            SpectralSites.HOST_FLUX,
            SpectralSites.DISK_FLUX,
            SpectralSites.TORUS_FLUX,
            SpectralSites.WAVELENGTH_OBS,
            SpectralSites.SPECTRUM_INDEX,
            SpectralSites.SCALE,
            "log_spectrum_scale_fit",
            "spectrum_agn_log_amplitude",
            "spectral_feature_amplitude_scale",
            "spectrum_host_capture_fraction",
            "spectroscopy_loglike",
            "photometry_sigma_total",
            "spectrum_sigma_tot",
            "sed_chi2",
            "sed_n_eff",
            "sed_reduced_chi2",
            "spectroscopy_chi2",
            "spectroscopy_n_eff",
            "spectroscopy_reduced_chi2",
            "joint_chi2",
            "joint_n_eff",
            "joint_reduced_chi2",
            "spectral_continuum_model",
            SpectralSites.LINE_FLUX,
            SpectralSites.LINE_APERTURE_FLUX,
            "spectral_line_model_broad",
            "spectral_line_model_narrow",
            "spectral_line_model_narrow_aperture",
            SpectralSites.LINE_AMPLITUDE,
            SpectralSites.LINE_CENTER_LN,
            SpectralSites.LINE_SIGMA_LN,
            SpectralSites.LINE_BROAD_MASK,
            "spectral_line_narrow_fwhm_kms",
            "spectral_line_narrow_amp_scale",
            SpectralSites.FEII_FLUX,
            SpectralSites.BALMER_FLUX,
            "spectral_balmer_series_model",
            "spectral_total_model",
            "spectral_line_photometry",
            "spectral_feii_photometry",
            "spectral_extrapolated_feii_photometry",
            "spectral_balmer_photometry",
            "spectral_extrapolated_broad_photometry",
            "spectral_extrapolated_narrow_photometry",
            "spectral_line_obs_sed",
            "spectral_feii_obs_sed",
            "spectral_balmer_obs_sed",
            "rest_wave",
            "obs_wave",
            SpectralSites.REDSHIFT,
            "nebular_line_scale_fit",
            "log_dust_luminosity_fit",
            "dust_alpha_fit",
            "dust_umin_fit",
            "sfh_burst_fraction_fit",
            "sfh_burst_age_gyr_fit",
            "sfh_burst_tau_gyr_fit",
            "log_sfr_fit",
            "nebular_logU_fit",
            "nebular_zgas_fit",
            "nebular_ne_fit",
            "nebular_f_esc_fit",
            "nebular_f_dust_fit",
            "nebular_f_dust_fraction_fit",
            "nebular_lines_width_fit",
            "nebular_corr_fit",
            "nebular_n_ly_young_fit",
            "nebular_n_ly_old_fit",
            "fracAGN_5100_fit",
            "log_agn_bol_luminosity_fit",
            "log_disk_luminosity_fit",
            "agn_transmission_5100_fit",
            "log_agn_l5100_dereddened_fit",
            "log_agn_l5100_attenuated_fit",
            "log_agn_bol_luminosity_dereddened_fit",
            "log_agn_bol_luminosity_attenuated_fit",
            "agn_nuclear_transmission_5100_fit",
            "log_agn_bol_luminosity_nuclear_attenuated_fit",
            "agn_variability_nev",
            "agn_systematics_width",
            "s_mean",
            "host_total_fluxes",
            "host_capture_source_fluxes",
            "agn_narrow_line_fluxes_total",
            "captured_agn_narrow_line_fluxes",
            "extended_capture_source_fluxes",
            "captured_extended_source_fluxes",
            "host_capture_fraction_fluxes",
            "log_host_capture_scale_arcsec_fit",
            "host_capture_slope_fit",
            "transmitted_fraction_fluxes",
        ]
        if kind == "photometry":
            return photometry_sites
        return photometry_sites + [
            "agn_fluxes",
            "host_fluxes",
            "dust_fluxes",
            "nebular_fluxes",
            "nebular_lines_fluxes",
            "nebular_continuum_fluxes",
            "disk_fluxes",
            "torus_fluxes",
            "feii_fluxes",
            "line_fluxes",
            "line_bl_fluxes",
            "line_nl_fluxes",
            "line_liner_fluxes",
            "balmer_fluxes",
            "host_age_weights",
            "host_lgmet_weights",
            "host_ssp_weights",
            "gal_sfr_table",
            "gal_smh_table",
            "total_rest_sed",
            "agn_rest_sed",
            "host_rest_sed",
            "host_total_rest_sed",
            "host_absorbed_rest_sed",
            "dust_rest_sed",
            "nebular_rest_sed",
            "nebular_lines_rest_sed",
            "nebular_continuum_rest_sed",
            "nebular_absorption_rest_sed",
            "disk_rest_sed",
            "torus_rest_sed",
            "feii_rest_sed",
            "line_rest_sed",
            "line_bl_rest_sed",
            "line_nl_rest_sed",
            "line_liner_rest_sed",
            "balmer_rest_sed",
            "total_obs_sed",
            "total_local_lines_obs_wave",
            "total_local_lines_obs_sed",
            "total_agn_lines_local_obs_wave",
            "total_agn_lines_local_obs_sed",
            "agn_lines_local_obs_wave",
            "agn_lines_local_obs_sed",
            "agn_obs_sed",
            "host_obs_sed",
            "host_total_obs_sed",
            "dust_obs_sed",
            "nebular_obs_sed",
            "nebular_lines_obs_sed",
            "nebular_lines_local_obs_wave",
            "nebular_lines_local_obs_sed",
            "nebular_continuum_obs_sed",
            "disk_obs_sed",
            "torus_obs_sed",
            "feii_obs_sed",
            "line_obs_sed",
            "line_bl_obs_sed",
            "line_nl_obs_sed",
            "line_liner_obs_sed",
            "balmer_obs_sed",
        ]

    def _make_result(
        self,
        *,
        method: str,
        path: str | Path | None = None,
        figure: Any = None,
        summary: dict[str, Any] | None = None,
    ) -> FitResult:
        """Build a public result object from the current mirrored fit state.

        Parameters
        ----------
        method : str
            Inference method label (``"map"``, ``"nuts"``, or ``"ns"``).
        path : str or pathlib.Path, optional
            Saved posterior-bundle path to record on the fit state.
        figure : Any, optional
            Figure handle to attach to the result.
        summary : dict[str, Any], optional
            Precomputed summary; computed via ``summary()`` when omitted.
        """
        state = self._ensure_fit_state()
        state.method = method
        if path is not None:
            state.path = Path(path)
        if figure is not None:
            state.figure = figure
        samples = state.samples
        map_result = state.map_result
        if method == "map" and map_result is not None and "median" in map_result:
            median = dict(map_result["median"])
        else:
            median = median_mapping(samples)
        if summary is None and samples is not None:
            try:
                summary = self.summary()
            except AttributeError:
                summary = None
        if summary is not None:
            state.summary = summary
        return FitResult(
            fitter=self,
            samples=samples,
            median=median,
            method=method,
            summary=summary,
            path=state.path,
            figure=state.figure,
            _state=state,
        )

    def _compute_predictive(
        self,
        *,
        _state: _FitState | None = None,
        kind: str = "plot",
        max_draws: int | None = None,
        extra_return_sites: Iterable[str] = (),
        required_return_sites: Iterable[str] = (),
        posterior_samples: Mapping[str, Any] | None = None,
        cache: bool = True,
    ) -> dict[str, Any]:
        """Generate and cache predictive outputs from posterior samples.

        Parameters
        ----------
        _state : _FitState, optional
            Fit state to read samples from and cache into; defaults to the
            fitter's own state.
        kind : str, optional
            Prediction product set, ``"plot"`` or ``"photometry"`` (or alias).
        max_draws : int, optional
            Maximum number of posterior draws to evaluate, evenly spaced over
            all stored draws (all chains); None uses all.
        extra_return_sites : iterable of str, optional
            Best-effort additional NumPyro sites to include alongside the
            selected product set.
        required_return_sites : iterable of str, optional
            Additional NumPyro sites that must be present in the prediction.
        posterior_samples : Mapping[str, Any], optional
            Explicit samples to predict from instead of the stored posterior;
            results from explicit samples are never cached.
        cache : bool, optional
            If True, reuse and store results in the predictive cache.
        """
        state = self._ensure_fit_state() if _state is None else _state
        kind = self._prediction_kind(kind)
        for argument_name, requested_sites in (
            ("extra_return_sites", extra_return_sites),
            ("required_return_sites", required_return_sites),
        ):
            if isinstance(requested_sites, (str, bytes)):
                raise TypeError(
                    f"{argument_name} must be an iterable of site-name strings, "
                    "not one string."
                )
        extra_return_sites = tuple(extra_return_sites)
        required_return_sites = tuple(required_return_sites)
        return_sites = self._prediction_return_sites(
            kind,
            extra_return_sites,
            required_return_sites,
        )
        samples = state.samples if posterior_samples is None else posterior_samples
        if samples is None:
            raise RuntimeError("No fitted posterior available. Run fit_map(), fit_nuts(), or fit_ns() first.")
        cache_key = self._prediction_cache_key(kind, max_draws, return_sites)
        cached = (
            cache
            and posterior_samples is None
            and state.predictive_cache is not None
            and cache_key in state.predictive_cache
        )
        if cached:
            predictive = dict(state.predictive_cache[cache_key])
        else:
            draw_samples = self._subset_prediction_samples(samples, max_draws)
            rng_key = jax.random.PRNGKey(self.config.inference.seed + 17)
            kwargs = {}
            if (state.approx_result or {}).get("method") == "laplace":
                # Use the complete paired sample, even for a subset of predictions.
                kwargs["center"] = {k: jnp.asarray(np.median(v, axis=0)) for k, v in state.samples.items()}
            predictive = self._stream_predictive_draws(
                draw_samples,
                **kwargs,
                kind=kind,
                rng_key=rng_key,
                return_sites=return_sites,
            )
        missing_required_sites = [
            site for site in required_return_sites if site not in predictive
        ]
        if missing_required_sites:
            raise ValueError(
                "Model did not produce required prediction sites: "
                f"{list(dict.fromkeys(missing_required_sites))}."
            )
        if not cached and cache and posterior_samples is None:
            if state.predictive_cache is None:
                state.predictive_cache = {}
            state.predictive_cache[cache_key] = predictive
            if kind == "plot" and max_draws is None:
                state.predictive = predictive
        return predictive

    def fit(
        self,
        progress_bar: bool = True,
    ):
        """Run the requested inference path and optional plotting/saving helpers.

        Parameters
        ----------
        progress_bar : bool, optional
            If True, show progress bars for Optax, NUTS, or nested-sampling
            backends when the backend supports them.

        Returns
        -------
        FitResult
            Result wrapper containing posterior samples or MAP values,
            summaries, optional figure handles, and persistence helpers.
        """
        inference = self.config.inference
        output = self.config.output
        method = str(inference.method).lower()
        output_dir = Path(output.output_dir)
        if method in ("laplace", "svi"):
            approx_kwargs: dict[str, Any] = {
                "progress_bar": progress_bar,
                "steps": inference.map_steps,
                "learning_rate": inference.learning_rate,
                "staged": inference.staged_map,
            }
            if inference.staged_steps is not None:
                approx_kwargs["staged_steps"] = inference.staged_steps
            fit_output = self.fit_laplace(**approx_kwargs) if method == "laplace" else self.fit_svi(**approx_kwargs)
        elif method in ("optax", "map"):
            map_kwargs: dict[str, Any] = {
                "progress_bar": progress_bar,
                "steps": inference.map_steps,
                "learning_rate": inference.learning_rate,
                "staged": inference.staged_map,
                "plot_init": bool(inference.plot_init or output.plot_init),
            }
            if inference.staged_steps is not None:
                map_kwargs["staged_steps"] = inference.staged_steps
            fit_output: dict[str, Any] | Any = self.fit_map(
                **map_kwargs,
            )
        elif method == "nuts":
            nuts_kwargs: dict[str, Any] = {
                "progress_bar": progress_bar,
                "num_warmup": inference.num_warmup,
                "num_samples": inference.num_samples,
                "num_chains": inference.num_chains,
                "target_accept_prob": inference.target_accept_prob,
                "dense_mass": inference.dense_mass,
                "max_tree_depth": inference.max_tree_depth,
                "use_map_init": inference.use_map_init,
            }
            fit_output = self.fit_nuts(
                **nuts_kwargs,
            )
        elif method in ("optax+nuts", "map+nuts"):
            map_kwargs = {
                "progress_bar": progress_bar,
                "steps": inference.map_steps,
                "learning_rate": inference.learning_rate,
                "staged": inference.staged_map,
                "plot_init": bool(inference.plot_init or output.plot_init),
            }
            if inference.staged_steps is not None:
                map_kwargs["staged_steps"] = inference.staged_steps
            self.fit_map(
                **map_kwargs,
            )
            self._compact_map_warm_start()
            nuts_kwargs = {
                "progress_bar": progress_bar,
                "num_warmup": inference.num_warmup,
                "num_samples": inference.num_samples,
                "num_chains": inference.num_chains,
                "target_accept_prob": inference.target_accept_prob,
                "dense_mass": inference.dense_mass,
                "max_tree_depth": inference.max_tree_depth,
                "use_map_init": inference.use_map_init,
            }
            fit_output = self.fit_nuts(
                **nuts_kwargs,
            )
        elif method == "ns":
            ns_kwargs: dict[str, Any] = {"progress_bar": progress_bar}
            if inference.ns_num_live_points is not None:
                ns_kwargs["num_live_points"] = inference.ns_num_live_points
            if inference.ns_max_samples is not None:
                ns_kwargs["max_samples"] = inference.ns_max_samples
            if inference.ns_dlogz is not None:
                ns_kwargs["dlogz"] = inference.ns_dlogz
            if inference.ns_resamples is not None:
                ns_kwargs["num_resamples"] = inference.ns_resamples
            ns_kwargs["difficult_model"] = bool(inference.ns_difficult_model)
            ns_kwargs["parameter_estimation"] = bool(inference.ns_parameter_estimation)
            if inference.ns_num_parallel_workers is not None:
                ns_kwargs["num_parallel_workers"] = inference.ns_num_parallel_workers
            if inference.ns_init_efficiency_threshold is not None:
                ns_kwargs["init_efficiency_threshold"] = inference.ns_init_efficiency_threshold
            if inference.ns_max_likelihood_evals is not None:
                ns_kwargs["max_likelihood_evals"] = inference.ns_max_likelihood_evals
            if inference.ns_efficiency_threshold is not None:
                ns_kwargs["efficiency_threshold"] = inference.ns_efficiency_threshold
            fit_output = self.fit_ns(**ns_kwargs)
        else:
            raise ValueError(
                "method must be one of: 'map' (or 'optax'), 'laplace', 'svi', 'nuts', "
                "'map+nuts' (or 'optax+nuts'), 'ns'"
            )

        saved_result_path = None
        saved_fig_path = None
        fig = None
        if output.save_result:
            if output.result_path is None:
                saved_result_path = self.save(output_dir)
            else:
                saved_result_path = self.save(output.result_path)
        if output.plot_fig or output.save_fig:
            fig_path = Path(output.fig_path) if output.fig_path is not None else None
            if fig_path is None and output.save_fig:
                fig_path = output_dir / f"{self.config.observation.object_id}_sed.png"
            fig = self.plot_sed(output_path=fig_path if output.save_fig else None, show=output.plot_fig or output.show_plot)
            if output.save_fig:
                saved_fig_path = Path(fig_path) if fig_path is not None else None

        return self._make_result(
            method=method,
            path=saved_result_path,
            figure=fig,
            summary=self.summary() if getattr(self, "samples", None) is not None else None,
        )

    def _compact_map_warm_start(self) -> None:
        """Keep only the MAP data needed to initialize a following NUTS fit.

        A combined ``optax+nuts`` run does not need the SVI optimizer state,
        staged-fit payload, or compiled MAP executables after optimization.
        Moving the median to host NumPy arrays before clearing JAX caches keeps
        the NUTS initial point numerically identical while releasing those
        transient allocations.
        """
        map_result = self.map_result
        if map_result is None or "median" not in map_result:
            return
        compact_result = {
            "median": {
                key: np.asarray(value)
                for key, value in map_result["median"].items()
            },
            "losses": np.asarray(map_result.get("losses", [])),
            "staged": bool(map_result.get("staged", False)),
        }
        if "starts" in map_result:
            compact_result.update(starts=map_result["starts"], best_start=map_result["best_start"])
        self.map_result = compact_result
        self.samples = {
            key: value[None, ...]
            for key, value in compact_result["median"].items()
        }
        del map_result
        gc.collect()
        jax.clear_caches()

    def _run_map_svi(
        self,
        model_fn,
        *,
        steps: int,
        learning_rate: float,
        progress_bar: bool,
        rng_seed: int,
        updates: dict,
        init_values: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any], float]:
        """Run one Optax/NumPyro AutoDelta MAP stage.

        Parameters
        ----------
        model_fn : callable
            NumPyro model to optimize (full or continuum warm-start model).
        steps : int
            Number of SVI optimization steps.
        learning_rate : float
            Adam learning rate.
        progress_bar : bool
            If True, show the SVI progress bar.
        rng_seed : int
            Seed for the SVI PRNG key.
        updates : dict
            Compiled steps shared by all starts of this fit.
        init_values : dict[str, Any], optional
            Initial site values for the AutoDelta guide; None uses defaults.
        """
        import optax
        from numpyro.optim import optax_to_numpyro

        if init_values:
            guide = AutoDelta(model_fn, init_loc_fn=init_to_value(values=init_values))
        else:
            guide = AutoDelta(model_fn)
        optimizer = optax_to_numpyro(optax.adam(learning_rate))
        svi = SVI(model_fn, guide, optimizer, loss=Trace_ELBO())
        rng_key = jax.random.PRNGKey(rng_seed)
        svi_result = _run_svi_steps(svi, rng_key, steps, progress_bar=progress_bar, updates=updates)
        median = guide.median(svi_result.params)
        # SVI.update returns the loss *before* its parameter update. Score
        # the actual final point under the full model for selection.
        return svi_result, median, float(svi.evaluate(svi_result.state))

    def fit_map(
        self,
        steps: int | None = None,
        learning_rate: float | None = None,
        progress_bar: bool = True,
        staged: bool | None = None,
        staged_steps: int | None = None,
        plot_init: bool | None = None,
    ):
        """Run four independent MAP optimizations.

        When hot dust is sampled, use the certified unconstrained mode
        search described in :meth:`fit_laplace`, including direct L-BFGS
        starts and dust retries. This also applies to SVI and NUTS warm
        starts. The winning potential is the sole entry in
        ``map_result["losses"]``. The Adam history, when present, is
        separate in ``adam_losses``. For other models, retain the lowest
        finite Adam solution and its loss history.

        Parameters
        ----------
        steps : int, optional
            Number of full-model SVI steps for each Adam start; defaults to
            ``config.inference.map_steps``.
        learning_rate : float, optional
            Adam learning rate; defaults to ``config.inference.learning_rate``.
        progress_bar : bool, optional
            If True, show SVI progress bars.
        staged : bool, optional
            If True, first fit the continuum/host warm-start model and use it
            to initialize the full MAP; defaults to
            ``config.inference.staged_map``.
        staged_steps : int, optional
            Stage-1 SVI steps; defaults to ``config.inference.staged_steps``,
            or ``max(1, steps // 3)`` when that is None.
        plot_init : bool, optional
            If True, plot the final full MAP solution and its stage-1
            continuum/host solution when the winning start had one. The same
            SED plotting style used for posterior results is used here.
        """
        refiner = None
        if getattr(getattr(self.config, "agn", None), "fit_agn", False):
            from .refinement import LaplaceRefiner

            candidate = LaplaceRefiner(self._model)
            if candidate.has_hot_dust:
                refiner = candidate
        return self._fit_map(steps, learning_rate, progress_bar, staged, staged_steps, plot_init, refiner)

    def _fit_map(self, steps, learning_rate, progress_bar, staged, staged_steps, plot_init, refiner=None):
        self._reset_fit_state()
        steps = int(self.config.inference.map_steps if steps is None else steps)
        learning_rate = float(self.config.inference.learning_rate if learning_rate is None else learning_rate)
        staged = bool(self.config.inference.staged_map if staged is None else staged)
        plot_init = bool(
            self.config.inference.plot_init or self.config.output.plot_init
            if plot_init is None
            else plot_init
        )
        if staged_steps is None:
            staged_steps = self.config.inference.staged_steps
        if steps < 1:
            raise ValueError("MAP requires at least one full-model step")
        continuum_steps = int(max(1, steps // 3) if staged_steps is None else staged_steps)
        updates = {}
        starts = []
        winner = None
        best_loss = np.inf
        dust = getattr(refiner, "has_hot_dust", False)
        if dust:
            from .dust_starts import dust_diagnostics, dust_start, photometry_starts

        # Always try four independent starts. Allow four additional Adam
        # starts if certification fails. A suspicious winner triggers two
        # dust resets and, for joint fits, up to four photometric starts.
        initial_points = {}
        retry_parent = None
        while True:
            index = len(starts)
            if index >= 4:
                if winner is None:
                    if refiner is None or index >= 8:
                        break
                elif retry_parent is None:
                    if not dust or not starts[winner[0]]["suspicious"]:
                        break
                    retry_parent = winner
                    retry_index = index
                    anchors = photometry_starts(
                        refiner, self.context, getattr(self.config.photometry, "photometry_method", None),
                        lambda: grahsp_photometric_model(self.context, include_components=True),
                        initial_points,
                    )
            seed = int(self.config.inference.seed) + 10 * index
            warmup = initial = result = None
            if dust and (index in (2, 3) or retry_parent is not None):
                if retry_parent is None:
                    point, overrides = dust_start(refiner, index - 2, seed=seed)
                    starts.append(dict(method="direct_lbfgs", seed=seed, full_seed=seed))
                else:
                    if index < retry_index + 2:
                        point, overrides = dust_start(refiner, index - retry_index, parent=retry_parent[2])
                        method, parent_index = "dust_retry", retry_parent[0]
                    else:
                        anchor = next(anchors, None)
                        if anchor is None:
                            break
                        parent_index, point, overrides = anchor
                        method = "photometry_retry"
                    parent = starts[parent_index]
                    starts.append(dict(method=method, parent_start=parent_index,
                                       seed=parent["seed"], full_seed=parent["full_seed"]))
                finite = all(np.isfinite(v).all() for v in point.values())
                starts[-1].update(initial_values=overrides, finite=finite, steps=0)
                score = np.inf
            else:
                if staged:
                    warmup, initial, _ = self._run_map_svi(
                        self._continuum_init_model,
                        steps=continuum_steps,
                        learning_rate=learning_rate,
                        progress_bar=progress_bar,
                        rng_seed=seed,
                        updates=updates,
                    )
                full_seed = seed + int(staged)
                result, point, score = self._run_map_svi(
                    self._model,
                    steps=steps,
                    learning_rate=learning_rate,
                    progress_bar=progress_bar,
                    rng_seed=full_seed,
                    init_values=initial,
                    updates=updates,
                )
                losses = np.asarray(result.losses)
                finite = bool(np.isfinite(score) and all(np.isfinite(v).all() for v in point.values()))
                tail = losses[-100:]
                starts.append({
                    "seed": seed,
                    "full_seed": full_seed,
                    "loss": score,
                    "finite": finite,
                    "steps": len(losses),
                    "tail_finite": bool(np.isfinite(tail).all()),
                    "tail_loss_change": float(score - tail[0]),
                })
            curvature = None
            if refiner is not None:
                record = starts[-1]
                if result is not None:
                    record.update(method="adam_lbfgs", adam_loss=score)
                record.update(certified=False, loss=float("inf"))
                if not finite:
                    continue
                if dust and index < 4:
                    initial_points[index] = point
                try:
                    point, score, checks, curvature = refiner.refine(point)
                except (FloatingPointError, np.linalg.LinAlgError) as exc:
                    record.update(finite=False, error=str(exc))
                    continue
                finite = bool(np.isfinite(score) and all(np.isfinite(v).all() for v in point.values()))
                record.update(checks, loss=score, finite=finite)
                if not finite or not checks["certified"]:
                    record["certified"] = False
                    continue
                if dust:
                    record.update(dust_diagnostics(refiner.model, point))
            if finite and score < best_loss:
                best_loss = score
                winner = index, result, point, warmup, initial, curvature
        if winner is None:
            if refiner is not None:
                raise RuntimeError(f"No certified Laplace mode in {len(starts)} starts: {starts}")
            raise RuntimeError("No finite MAP solution in four starts")
        best_start, svi_result, median, stage1_result, stage1_median, curvature = winner
        if refiner is not None:
            refiner.winning_curvature = curvature
        if plot_init and staged and stage1_median is not None:
            self._plot_map_initialization(
                stage1_median,
                stage_name="Stage 1 continuum/host MAP initialization",
                attr_prefix="init_stage1",
                include_sed_agn_features=True,
                include_spectral_features=True,
                include_spectral_lines=False,
                include_spectral_bal=False,
            )
        self.map_result = {
            "starts": starts,
            "best_start": best_start,
            "params": svi_result.params if svi_result is not None else {},
            "median": median,
            "losses": np.asarray(getattr(svi_result, "losses", [])),
            "staged": stage1_result is not None,
        }
        if refiner is not None:
            self.map_result["adam_params"] = self.map_result.pop("params")
            self.map_result["adam_losses"] = self.map_result["losses"]
            self.map_result["losses"] = np.asarray([best_loss])
        if stage1_result is not None and stage1_median is not None:
            self.map_result["stage1"] = {
                "params": stage1_result.params,
                "median": stage1_median,
                "losses": np.asarray(getattr(stage1_result, "losses", [])),
            }
        if plot_init:
            self._plot_map_initialization(
                median,
                stage_name="Stage 2 full MAP initialization" if stage1_median is not None else "Full MAP initialization",
                attr_prefix="init_stage2" if stage1_median is not None else "init_map",
                include_sed_agn_features=True,
                include_spectral_features=True,
                include_spectral_lines=True,
                include_spectral_bal=True,
            )
        self.samples = {k: np.asarray(v)[None, ...] for k, v in median.items()}
        self.predictive = None
        return self._make_result(method="map")

    def _plot_map_initialization(
        self,
        median: Mapping[str, Any],
        *,
        stage_name: str,
        attr_prefix: str,
        include_sed_agn_features: bool,
        include_spectral_features: bool,
        include_spectral_lines: bool,
        include_spectral_bal: bool,
    ):
        """Plot and retain one MAP solution using the standard SED figure.

        The temporary predictive state is isolated from the fit state so that
        plotting a warm start cannot alter the MAP point passed to NUTS.
        """
        samples = {key: np.asarray(value)[None, ...] for key, value in median.items()}
        model = lambda: grahsp_photometric_model(
            self.context,
            include_components=True,
            include_sed_agn_features=include_sed_agn_features,
            include_spectral_features=include_spectral_features,
            include_spectral_lines=include_spectral_lines,
            include_spectral_bal=include_spectral_bal,
        )
        return_sites = self._prediction_return_sites("plot")
        pred = Predictive(
            model,
            posterior_samples=samples,
            return_sites=return_sites,
        )(jax.random.PRNGKey(self.config.inference.seed + 16))
        predictive = {key: np.asarray(value) for key, value in pred.items()}

        previous_state = self._fit_state
        try:
            self._fit_state = _FitState(
                method="map_init",
                samples=samples,
                predictive=predictive,
                predictive_cache={
                    self._prediction_cache_key("plot", None, return_sites): predictive
                },
            )
            fig = self.plot_sed(show=True, title=stage_name)
        finally:
            self._fit_state = previous_state

        setattr(self, f"{attr_prefix}_samples", samples)
        setattr(self, f"{attr_prefix}_predictive", predictive)
        setattr(self, f"{attr_prefix}_figure", fig)
        return fig

    def _map_for_gaussian_approx(self, *, steps, learning_rate, staged, staged_steps, progress_bar):
        """Return the MAP point and the SVI model's support transforms."""
        self.fit_map(
            steps=steps,
            learning_rate=learning_rate,
            staged=staged,
            staged_steps=staged_steps,
            progress_bar=progress_bar,
        )
        map_result = self.map_result
        model = self._model
        return map_result, model, site_transforms(latent_sites(model))

    def fit_laplace(
        self,
        num_samples: int | None = None,
        steps: int | None = None,
        learning_rate: float | None = None,
        staged: bool | None = None,
        staged_steps: int | None = None,
        progress_bar: bool = True,
    ):
        """Run MAP and propagate linearized Laplace uncertainty to physical outputs.

        Parameter draws occur in opposite pairs. Their marginal medians equal
        the optimized values. Gaussian tails may leave the physical support.
        Use predict() for model outputs and linearized_values for custom
        functions of the parameters. Do not use these draws as NUTS starts.

        The posterior is approximated by a Gaussian in NumPyro's unconstrained
        parameter space, centred on the MAP with the inverse Hessian of the negative
        log posterior as covariance. Four starts run curvature-scaled L-BFGS-B,
        followed by Newton steps where that stalls. For AGN dust fits, two
        starts use Adam first and two start directly with distinct dust and
        continuum values. Other models use Adam for all four. Up to four
        further starts run if none is certified. A certified winner with
        reported SED reduced chi-square above 5 or AGN systematic width
        above 0.5 triggers two dust resets. The lowest certified potential
        determines the mode and Hessian. The approximation is
        accurate for well-constrained, near-Gaussian posteriors; it is not reliable
        for multimodal posteriors or parameters pushed against a prior bound.

        Parameters
        ----------
        num_samples : int, optional
            Number of draws; defaults to ``config.inference.num_samples``.
        steps, learning_rate, staged, staged_steps : optional
            MAP settings, as in :meth:`fit_map`.
        progress_bar : bool, optional
            If True, show the MAP progress bar.

        Returns
        -------
        FitResult
            Result with ``num_samples`` posterior draws of every latent site.
            ``fitter.approx_result["hessian_min_eigenvalue"] <= 0`` means the Hessian
            was not positive definite and flat directions were regularized.
        """
        num_samples = int(self.config.inference.num_samples if num_samples is None else num_samples)
        from .refinement import LaplaceRefiner

        refiner = LaplaceRefiner(self._model)
        self._fit_map(steps, learning_rate, progress_bar, staged, staged_steps, None, refiner)
        map_result = self.map_result
        key = jax.random.PRNGKey(self.config.inference.seed + 2)
        draws, min_eig = _draw_from_hessian(
            *refiner.winning_curvature, refiner.unravel, refiner.transforms, num_samples, key
        )
        self._fit_state = _FitState(map_result=map_result, method="laplace")
        self._fit_state.approx_result = {"method": "laplace", "hessian_min_eigenvalue": float(min_eig)}
        self.samples = {k: np.asarray(v) for k, v in draws.items()}
        self.predictive = None
        return self._make_result(method="laplace")

    def fit_svi(
        self,
        num_samples: int | None = None,
        steps: int | None = None,
        learning_rate: float | None = None,
        staged: bool | None = None,
        staged_steps: int | None = None,
        svi_steps: int | None = None,
        svi_learning_rate: float | None = None,
        num_particles: int | None = None,
        full_rank: bool | None = None,
        progress_bar: bool = True,
    ):
        """Run the MAP, then fit a Gaussian variational posterior started at the MAP.

        Stochastic variational inference maximizes the evidence lower bound over
        Gaussians in NumPyro's unconstrained parameter space (full covariance by
        default, like ``AutoMultivariateNormal``). It costs more than
        :meth:`fit_laplace` but uses the posterior over a region instead of its
        curvature at one point, so it copes better with skewed or curved posteriors.

        Parameters
        ----------
        num_samples : int, optional
            Number of draws; defaults to ``config.inference.num_samples``.
        steps, learning_rate, staged, staged_steps : optional
            MAP settings, as in :meth:`fit_map`.
        svi_steps : int, optional
            Variational optimization steps; defaults to ``config.inference.svi_steps``.
        svi_learning_rate : float, optional
            Adam learning rate; defaults to ``config.inference.svi_learning_rate``,
            or ``learning_rate`` when that is None.
        num_particles : int, optional
            Monte Carlo draws per ELBO evaluation; defaults to
            ``config.inference.svi_num_particles``.
        full_rank : bool, optional
            Full (True) or diagonal (False) covariance; defaults to
            ``config.inference.svi_full_rank``.
        progress_bar : bool, optional
            If True, show the MAP progress bar.

        Returns
        -------
        FitResult
            Result with ``num_samples`` posterior draws of every latent site.
            ``fitter.approx_result["losses"]`` holds the negative ELBO per step.
        """
        inference = self.config.inference
        num_samples = int(inference.num_samples if num_samples is None else num_samples)
        svi_steps = int(inference.svi_steps if svi_steps is None else svi_steps)
        if svi_learning_rate is None:
            svi_learning_rate = inference.svi_learning_rate
        if svi_learning_rate is None:
            svi_learning_rate = inference.learning_rate if learning_rate is None else learning_rate
        num_particles = int(inference.svi_num_particles if num_particles is None else num_particles)
        full_rank = bool(inference.svi_full_rank if full_rank is None else full_rank)
        map_result, model, transforms = self._map_for_gaussian_approx(
            steps=steps, learning_rate=learning_rate, staged=staged, staged_steps=staged_steps, progress_bar=progress_bar
        )
        key = jax.random.PRNGKey(inference.seed + 3)
        draws, losses = jax.jit(
            lambda k: gaussian_vi(
                model,
                (),
                map_result["median"],
                transforms,
                steps=svi_steps,
                learning_rate=float(svi_learning_rate),
                num_particles=num_particles,
                full_rank=full_rank,
                num_samples=num_samples,
                rng_key=k,
            )
        )(key)
        self._fit_state = _FitState(map_result=map_result, method="svi")
        self._fit_state.approx_result = {"method": "svi", "losses": np.asarray(losses), "full_rank": full_rank}
        self.samples = {k: np.asarray(v) for k, v in draws.items()}
        self.predictive = None
        return self._make_result(method="svi")

    def fit_nuts(
        self,
        num_warmup: int | None = None,
        num_samples: int | None = None,
        num_chains: int | None = None,
        target_accept_prob: float | None = None,
        dense_mass: bool | str | list[tuple[str, ...]] | None = None,
        max_tree_depth: int | None = None,
        warmup_max_tree_depth: int | None = None,
        use_map_init: bool = True,
        progress_bar: bool = True,
    ):
        """Run NUTS sampling, optionally initializing from the MAP solution.

        A requested MAP initialization uses :meth:`fit_map`, including its
        certified hot-dust search. Only the physical mode enters NUTS.

        Parameters
        ----------
        num_warmup : int, optional
            Warmup iterations per chain; defaults to ``config.inference``.
        num_samples : int, optional
            Retained draws per chain; defaults to ``config.inference``.
        num_chains : int, optional
            Number of MCMC chains; defaults to ``config.inference``.
        target_accept_prob : float, optional
            NUTS step-size adaptation target; defaults to ``config.inference``.
        dense_mass : bool, str, or list of tuples, optional
            NUTS mass-matrix structure. ``"blocks"`` adapts conditional SED
            and spectral blocks, ``True`` uses one global dense matrix, and
            ``False`` uses a diagonal matrix. A NumPyro block list may also be
            supplied directly.
        max_tree_depth : int, optional
            Tree-depth limit for retained draws; defaults to
            ``config.inference.max_tree_depth``.
        warmup_max_tree_depth : int, optional
            Warmup-only tree-depth limit. ``None`` uses the retained-draw
            ``max_tree_depth``; set a larger value explicitly when adaptation
            requires longer trajectories.
        use_map_init : bool, optional
            If True, initialize chains at the MAP median, running
            ``fit_map`` first when no MAP result exists.
        progress_bar : bool, optional
            If True, show MAP and MCMC progress bars.
        """
        if use_map_init and self.map_result is None:
            self.fit_map(progress_bar=progress_bar)
        map_result = self.map_result
        self._fit_state = _FitState(map_result=map_result, method="nuts")
        inference = self.config.inference
        num_warmup = int(inference.num_warmup if num_warmup is None else num_warmup)
        num_samples = int(inference.num_samples if num_samples is None else num_samples)
        num_chains = int(inference.num_chains if num_chains is None else num_chains)
        target_accept_prob = float(
            inference.target_accept_prob
            if target_accept_prob is None
            else target_accept_prob
        )
        dense_mass_setting = inference.dense_mass if dense_mass is None else dense_mass
        max_tree_depth = int(
            inference.max_tree_depth if max_tree_depth is None else max_tree_depth
        )
        warmup_depth = (
            inference.warmup_max_tree_depth
            if warmup_max_tree_depth is None
            else warmup_max_tree_depth
        )
        warmup_depth = max_tree_depth if warmup_depth is None else int(warmup_depth)
        if max_tree_depth < 1 or warmup_depth < 1:
            raise ValueError("NUTS tree-depth limits must be positive integers.")
        kernel_max_tree_depth = (
            max_tree_depth
            if warmup_depth == max_tree_depth
            else (warmup_depth, max_tree_depth)
        )
        init_values = None
        if use_map_init and self.map_result is not None:
            init_values = {
                key: np.asarray(value)
                for key, value in self.map_result["median"].items()
                if np.ndim(value) != 0 or np.isfinite(value)
            }
        physical_init_values = init_values
        nuts_model = self._model
        reparameterized_sites = {}
        use_normalization_reparam = bool(
            inference.reparameterize_normalizations
            and self.config.spectroscopy is not None
            and bool(self.config.spectroscopy_list)
            and (
                self.config.photometry is not None
                if self.config.likelihood.fit_spectrum_scale is None
                else bool(self.config.likelihood.fit_spectrum_scale)
            )
        )
        use_spectral_feature_reparam = (
            _uses_spectral_feature_reparameterization(self.config)
        )
        if (
            use_normalization_reparam
            or use_spectral_feature_reparam
        ):
            nuts_model, init_values, reparameterized_sites = (
                _prepare_nuts_reparameterization(
                    nuts_model,
                    init_values,
                    inference.seed + 101,
                    reparameterize_additive_pivots=use_normalization_reparam,
                    reparameterize_spectral_features=(
                        use_spectral_feature_reparam
                    ),
                )
            )
        block_aliases = {"blocks", "block", "block_dense", "auto"}
        use_blocks = (
            isinstance(dense_mass_setting, str)
            and dense_mass_setting.strip().lower().replace("-", "_") in block_aliases
        )
        if use_blocks:
            # Build blocks under public/scientific names, then map
            # them to the exact NUTS-only auxiliary coordinates. This keeps
            # reparameterized Uniform sites in their intended AGN/host blocks.
            physical_latent_values = physical_init_values or _trace_latent_values(
                self._model,
                inference.seed,
            )
            physical_mass_structure = _resolve_dense_mass_structure(
                dense_mass_setting,
                physical_latent_values,
                context=getattr(self, "context", None),
            )
            mass_matrix_structure = _remap_dense_mass_sites(
                physical_mass_structure,
                reparameterized_sites,
            )
        else:
            dense_mass_setting = _remap_dense_mass_sites(
                dense_mass_setting,
                reparameterized_sites,
            )
            mass_matrix_structure = _resolve_dense_mass_structure(
                dense_mass_setting,
                init_values or {},
                context=getattr(self, "context", None),
            )
        init_strategy = init_to_value(values=init_values) if init_values else init_to_uniform()
        kernel_options = dict(
            target_accept_prob=target_accept_prob,
            dense_mass=mass_matrix_structure,
            max_tree_depth=kernel_max_tree_depth,
            find_heuristic_step_size=True,
        )
        rng_key = jax.random.PRNGKey(inference.seed + 1)
        init_params = None
        kernel = NUTS(nuts_model, init_strategy=init_strategy, **kernel_options)
        constrain_fn = _defer_nuts_postprocessing(kernel)
        if bool(getattr(inference, "nuts_gradient_callback", False)):
            _use_callback_gradient(kernel, rng_key, init_strategy)
        mcmc = MCMC(
            kernel,
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            progress_bar=progress_bar,
            jit_model_args=False,
        )
        mcmc.run(
            rng_key,
            init_params=init_params,
            extra_fields=(
                "num_steps",
                "accept_prob",
                "potential_energy",
                "energy",
            ),
        )
        if constrain_fn is not None:
            _postprocess_nuts_draws(mcmc, constrain_fn((), {}))
        # NumPyro writes this directly to stdout, so it is visible both in a
        # terminal and as captured output beneath a notebook cell. For exact
        # sampler-only pivots, report the scientific parameter rather than the
        # internal auxiliary coordinate.
        _print_physical_nuts_summary(mcmc, reparameterized_sites)
        samples = _physical_nuts_samples(
            mcmc,
            reparameterized_sites,
            group_by_chain=False,
        )
        transition_diagnostics = nuts_transition_diagnostics(
            mcmc,
            max_tree_depth=max_tree_depth,
        )
        metric_diagnostics = nuts_metric_diagnostics(mcmc)
        self.nuts_result = {
            "mcmc": mcmc,
            "mass_matrix_structure": mass_matrix_structure,
            "max_tree_depth": kernel_max_tree_depth,
            "transition_diagnostics": transition_diagnostics,
            "metric_diagnostics": metric_diagnostics,
            "reparameterized_sites": reparameterized_sites,
        }
        self.samples = {k: np.asarray(v) for k, v in samples.items()}
        self.predictive = None
        return self._make_result(method="nuts")

    def fit_ns(
        self,
        num_live_points: int | None = None,
        max_samples: int | None = None,
        dlogz: float | None = None,
        num_resamples: int | None = None,
        difficult_model: bool | None = None,
        parameter_estimation: bool | None = None,
        num_parallel_workers: int | None = None,
        init_efficiency_threshold: float | None = None,
        max_likelihood_evals: int | None = None,
        efficiency_threshold: float | None = None,
        ns_difficult_model: bool | None = None,
        ns_parameter_estimation: bool | None = None,
        ns_num_parallel_workers: int | None = None,
        ns_init_efficiency_threshold: float | None = None,
        ns_max_likelihood_evals: int | None = None,
        ns_efficiency_threshold: float | None = None,
        ns_resamples: int | None = None,
        progress_bar: bool = True,
    ):
        """Run full-model nested sampling and resample equal-weight posterior draws.

        Parameters
        ----------
        num_live_points : int, optional
            Number of jaxns live points; defaults to
            ``config.inference.ns_num_live_points``.
        max_samples : int, optional
            Maximum number of nested-sampling samples to store.
        dlogz : float, optional
            Evidence-uncertainty termination threshold (``dlogZ``).
        num_resamples : int, optional
            Number of equal-weight posterior draws to resample; falls back to
            ``config.inference.num_samples`` when unset everywhere.
        difficult_model : bool, optional
            Enable the jaxns ``difficult_model`` setting.
        parameter_estimation : bool, optional
            Enable the jaxns ``parameter_estimation`` setting.
        num_parallel_workers : int, optional
            Number of parallel jaxns workers.
        init_efficiency_threshold : float, optional
            jaxns initial-efficiency threshold.
        max_likelihood_evals : int, optional
            Termination cap on likelihood evaluations.
        efficiency_threshold : float, optional
            Termination threshold on sampling efficiency.
        ns_difficult_model : bool, optional
            Config-style alias of ``difficult_model``; overrides it when given.
        ns_parameter_estimation : bool, optional
            Config-style alias of ``parameter_estimation``; overrides it when
            given.
        ns_num_parallel_workers : int, optional
            Alias of ``num_parallel_workers``, used only when that is None.
        ns_init_efficiency_threshold : float, optional
            Alias of ``init_efficiency_threshold``, used only when that is None.
        ns_max_likelihood_evals : int, optional
            Alias of ``max_likelihood_evals``, used only when that is None.
        ns_efficiency_threshold : float, optional
            Alias of ``efficiency_threshold``, used only when that is None.
        ns_resamples : int, optional
            Alias of ``num_resamples``, used only when that is None.
        progress_bar : bool, optional
            If True, run the nested sampler in verbose mode.
        """
        self._reset_fit_state()
        NestedSampler = _get_nested_sampler_cls()

        if ns_difficult_model is not None:
            difficult_model = ns_difficult_model
        if ns_parameter_estimation is not None:
            parameter_estimation = ns_parameter_estimation
        if ns_num_parallel_workers is not None and num_parallel_workers is None:
            num_parallel_workers = ns_num_parallel_workers
        if ns_init_efficiency_threshold is not None and init_efficiency_threshold is None:
            init_efficiency_threshold = ns_init_efficiency_threshold
        if ns_max_likelihood_evals is not None and max_likelihood_evals is None:
            max_likelihood_evals = ns_max_likelihood_evals
        if ns_efficiency_threshold is not None and efficiency_threshold is None:
            efficiency_threshold = ns_efficiency_threshold
        if ns_resamples is not None and num_resamples is None:
            num_resamples = ns_resamples
        inference = self.config.inference
        if num_live_points is None:
            num_live_points = inference.ns_num_live_points
        if max_samples is None:
            max_samples = inference.ns_max_samples
        if dlogz is None:
            dlogz = inference.ns_dlogz
        if num_resamples is None:
            num_resamples = inference.ns_resamples
        if difficult_model is None:
            difficult_model = inference.ns_difficult_model
        if parameter_estimation is None:
            parameter_estimation = inference.ns_parameter_estimation
        if num_parallel_workers is None:
            num_parallel_workers = inference.ns_num_parallel_workers
        if init_efficiency_threshold is None:
            init_efficiency_threshold = inference.ns_init_efficiency_threshold
        if max_likelihood_evals is None:
            max_likelihood_evals = inference.ns_max_likelihood_evals
        if efficiency_threshold is None:
            efficiency_threshold = inference.ns_efficiency_threshold

        constructor_kwargs: dict[str, Any] = {"verbose": bool(progress_bar)}
        if num_live_points is not None:
            constructor_kwargs["num_live_points"] = int(num_live_points)
        constructor_kwargs["max_samples"] = None if max_samples is None else int(max_samples)
        if difficult_model:
            constructor_kwargs["difficult_model"] = bool(difficult_model)
        if parameter_estimation:
            constructor_kwargs["parameter_estimation"] = bool(parameter_estimation)
        if num_parallel_workers is not None:
            constructor_kwargs["num_parallel_workers"] = int(num_parallel_workers)
        if init_efficiency_threshold is not None:
            constructor_kwargs["init_efficiency_threshold"] = float(init_efficiency_threshold)
        termination_kwargs: dict[str, Any] = {}
        if dlogz is not None:
            termination_kwargs["dlogZ"] = float(dlogz)
        if max_likelihood_evals is not None:
            termination_kwargs["max_num_likelihood_evaluations"] = int(max_likelihood_evals)
        if efficiency_threshold is not None:
            termination_kwargs["efficiency_threshold"] = float(efficiency_threshold)

        sampler = NestedSampler(
            self._model,
            constructor_kwargs=constructor_kwargs,
            termination_kwargs=termination_kwargs,
        )
        rng_key = jax.random.PRNGKey(self.config.inference.seed + 2)
        sampler.run(rng_key)
        posterior_rng_key = jax.random.PRNGKey(self.config.inference.seed + 3)
        posterior_num_samples = int(self.config.inference.num_samples if num_resamples is None else num_resamples)
        samples = sampler.get_samples(
            posterior_rng_key,
            num_samples=posterior_num_samples,
            group_by_chain=False,
        )
        self.ns_result = {
            "sampler": sampler,
            "results": getattr(sampler, "_results", None),
            "constructor_kwargs": dict(getattr(sampler, "constructor_kwargs", constructor_kwargs)),
            "termination_kwargs": dict(getattr(sampler, "termination_kwargs", termination_kwargs)),
            "num_resamples": posterior_num_samples,
        }
        self.samples = {k: np.asarray(v) for k, v in samples.items()}
        self.predictive = None
        return self._make_result(method="ns")

    def predict(
        self,
        posterior: str = "latest",
        *,
        kind: str = "plot",
        max_draws: int | None = None,
        extra_return_sites: Iterable[str] = (),
        required_return_sites: Iterable[str] = (),
        cache: bool = True,
        _state: _FitState | None = None,
    ) -> dict[str, Any]:
        """Return cached predictive outputs or generate them on demand.

        ``kind="photometry"`` returns lightweight photometry/spectrum products.
        ``kind="plot"`` returns the full component SED products used by plotting.

        Parameters
        ----------
        posterior : {"latest"}, optional
            Posterior selection. Currently ``"latest"`` uses the most recent
            fit state attached to the fitter or result.
        kind : {"plot", "photometry"}, optional
            Prediction payload to compute. ``"photometry"`` skips expensive
            full component SED arrays where possible; ``"plot"`` includes the
            component arrays used by :meth:`plot_sed`.
        max_draws : int, optional
            Maximum number of posterior draws to evaluate, evenly spaced over
            all stored draws so that every chain is represented. If omitted,
            all available draws are used.
        extra_return_sites : iterable of str, optional
            Best-effort additional NumPyro sample or deterministic sites to
            return with the standard products selected by ``kind``.
        required_return_sites : iterable of str, optional
            Additional sites to return, raising an error if the active model
            does not produce any of them.
        cache : bool, optional
            Reuse and populate a cache specific to the prediction kind, draw
            limit, and complete requested-site set.
        _state : _FitState, optional
            Internal fit-state override used by :class:`FitResult`.

        Returns
        -------
        dict
            Posterior predictive arrays keyed by deterministic site name.
        """
        state = self._ensure_fit_state() if _state is None else _state
        kind = self._prediction_kind(kind)
        return self._compute_predictive(
            _state=state,
            kind=kind,
            max_draws=max_draws,
            extra_return_sites=extra_return_sites,
            required_return_sites=required_return_sites,
            cache=cache,
        )

    def predict_median(
        self,
        posterior: str = "latest",
        *,
        kind: str = "plot",
        extra_return_sites: Iterable[str] = (),
        required_return_sites: Iterable[str] = (),
        _state: _FitState | None = None,
    ) -> dict[str, Any]:
        """Evaluate predictive products once at the posterior median parameters.

        Parameters
        ----------
        posterior : {"latest"}, optional
            Posterior selection. Currently ``"latest"`` uses the most recent
            fit state attached to the fitter or result.
        kind : {"plot", "photometry"}, optional
            Prediction payload to compute at the posterior median.
        extra_return_sites : iterable of str, optional
            Additional NumPyro sample or deterministic sites to return.
        required_return_sites : iterable of str, optional
            Additional sites that must be present in the prediction.
        _state : _FitState, optional
            Internal fit-state override used by :class:`FitResult`.

        Returns
        -------
        dict
            Predictive arrays evaluated once at posterior-median parameters.
        """
        state = self._ensure_fit_state() if _state is None else _state
        if state.samples is None:
            raise RuntimeError("No fitted posterior available. Run fit_map(), fit_nuts(), or fit_ns() first.")
        median_samples = self._median_prediction_samples(state.samples)
        return self._compute_predictive(
            _state=state,
            kind=kind,
            extra_return_sites=extra_return_sites,
            required_return_sites=required_return_sites,
            posterior_samples=median_samples,
            cache=False,
        )

    def spectral_line_metadata(self) -> dict[str, Any]:
        """Return ordered metadata for the active built-in line components.

        The ordering exactly matches the final axis of the
        ``spectral_line_*_per_component`` predictive arrays. Component names
        are stable labels such as ``Hb_br_1`` and ``Hb_br_2``.
        """
        if not self.config.spectroscopy_list or not self.config.agn.fit_lines:
            return {}
        from ..model.joint_spectrum import _fixed_spectral_line_coverage_rest
        from ..spectral.api import SpectralComponentConfig, build_joint_tied_line_meta

        component_config = SpectralComponentConfig(
            use_lines=True,
            tied_lines=bool(self.config.agn.tied_lines),
            line_table=self.config.agn.line_table,
            line_prior_config=self.context.spectral_prior_config,
            line_coverage_rest=_fixed_spectral_line_coverage_rest(
                self.context, self.config
            ),
            include_elg_narrow_lines=bool(
                self.config.agn.include_elg_narrow_lines
            ),
            include_high_ionization_lines=bool(
                self.config.agn.include_high_ionization_lines
            ),
        )
        metadata = build_joint_tied_line_meta(component_config)
        return {} if metadata is None else dict(metadata)

    def recovered_log_stellar_mass(self, *, _state: _FitState | None = None) -> float:
        """Return the median recovered stellar mass from the fitted posterior.

        Parameters
        ----------
        _state : _FitState, optional
            Fit state to read; defaults to the fitter's own state.
        """
        state = self._ensure_fit_state() if _state is None else _state
        if state.samples is not None and "log_stellar_mass" in state.samples:
            return float(np.median(np.asarray(state.samples["log_stellar_mass"], dtype=float)))
        if state.map_result is not None and "median" in state.map_result and "log_stellar_mass" in state.map_result["median"]:
            return float(np.asarray(state.map_result["median"]["log_stellar_mass"], dtype=float))
        raise RuntimeError("No recovered stellar mass available. Run fit_map(), fit_nuts(), or fit_ns() first.")

    def summary(self, *, _state: _FitState | None = None) -> dict[str, Any]:
        """Summarize posterior medians and selected derived quantities.

        Parameters
        ----------
        _state : _FitState, optional
            Fit state to summarize and update; defaults to the fitter's own
            state.
        """
        state = self._ensure_fit_state() if _state is None else _state
        if state.samples is None:
            raise RuntimeError("No fitted posterior available.")
        out: dict[str, Any] = {}
        for key, value in state.samples.items():
            arr = np.asarray(value)
            out[f"{key}_median"] = np.median(arr, axis=0).tolist() if arr.ndim > 1 else float(np.median(arr))
        if "host_age_weights" in state.samples:
            ages = np.power(10.0, np.asarray(self.context.ssp_data.ssp_lg_age_gyr, dtype=float))
            age_weights = np.median(np.asarray(state.samples["host_age_weights"]), axis=0)
            age_weight_sum = np.sum(age_weights)
            out["host_age_weighted_gyr"] = float(np.sum(age_weights * ages) / age_weight_sum) if age_weight_sum > 0 else -1.0
        if "host_lgmet_weights" in state.samples:
            mets = np.asarray(self.context.ssp_data.ssp_lgmet, dtype=float)
            lgmet_weights = np.median(np.asarray(state.samples["host_lgmet_weights"]), axis=0)
            lgmet_weight_sum = np.sum(lgmet_weights)
            out["host_lgmet_weighted"] = float(np.sum(lgmet_weights * mets) / lgmet_weight_sum) if lgmet_weight_sum > 0 else -99.0
        if "gal_lgmet" in state.samples:
            out["gal_lgmet_fit"] = float(np.median(np.asarray(state.samples["gal_lgmet"], dtype=float)))
        if "gal_lgmet_scatter" in state.samples:
            out["gal_lgmet_scatter_fit"] = float(np.median(np.asarray(state.samples["gal_lgmet_scatter"], dtype=float)))
        if "log_stellar_mass" in state.samples:
            out["log_stellar_mass_fit"] = self.recovered_log_stellar_mass(_state=state)
        if "dust_alpha" in state.samples:
            out["dust_alpha_fit"] = float(np.median(np.asarray(state.samples["dust_alpha"], dtype=float)))
        if "dust_umin" in state.samples:
            out["dust_umin_fit"] = float(np.median(np.asarray(state.samples["dust_umin"], dtype=float)))
        if state.predictive is not None:
            out["pred_fluxes_median"] = np.median(np.asarray(state.predictive["pred_fluxes"]), axis=0).tolist()
            if "log_dust_luminosity_fit" in state.predictive:
                out["log_dust_luminosity_fit"] = float(np.median(np.asarray(state.predictive["log_dust_luminosity_fit"], dtype=float)))
            if "log_agn_bol_luminosity_fit" in state.predictive:
                out["log_agn_bol_luminosity_fit"] = float(np.median(np.asarray(state.predictive["log_agn_bol_luminosity_fit"], dtype=float)))
            if "log_disk_luminosity_fit" in state.predictive:
                out["log_disk_luminosity_fit"] = float(np.median(np.asarray(state.predictive["log_disk_luminosity_fit"], dtype=float)))
            for key in ("log_agn_l5100_attenuated_fit", "log_agn_bol_luminosity_attenuated_fit"):
                if key in state.predictive:
                    out[key] = float(np.median(np.asarray(state.predictive[key], dtype=float)))
        state.summary = out
        return out

    @staticmethod
    def _gzip_kwargs(arr) -> dict[str, Any]:
        """Return dataset compression options: gzip + shuffle for non-scalar arrays."""
        return {"compression": "gzip", "shuffle": True} if np.ndim(arr) > 0 else {}

    @staticmethod
    def _node_type(node, default: str) -> str:
        """Return a node's ``node_type`` attribute as ``str``."""
        node_type = node.attrs.get("node_type", default)
        return node_type.decode("utf-8") if isinstance(node_type, bytes) else node_type

    @classmethod
    def _write_hdf5_node(cls, parent, name, value):
        """Write one recursively serialized Python value into an HDF5 group.

        Parameters
        ----------
        parent : h5py.Group
            Parent HDF5 group.
        name : str
            Child dataset or group name.
        value : object
            Python scalar, array, mapping, sequence, or ``None`` to write.
        """
        if value is None:
            grp = parent.create_group(name)
            grp.attrs["node_type"] = "none"
            return

        if isinstance(value, dict):
            grp = parent.create_group(name)
            grp.attrs["node_type"] = "dict"
            for idx, (key, item) in enumerate(value.items()):
                item_grp = grp.create_group(f"item_{idx:08d}")
                cls._write_hdf5_node(item_grp, "key", str(key))
                cls._write_hdf5_node(item_grp, "value", item)
            return

        if isinstance(value, (list, tuple)):
            kind = "list" if isinstance(value, list) else "tuple"
            compact = cls._compact_scalar_sequence(value)
            if compact is not None:
                ds = parent.create_dataset(name, data=compact, compression="gzip", shuffle=True)
                ds.attrs["node_type"] = f"{kind}_array"
                return
            grp = parent.create_group(name)
            grp.attrs["node_type"] = kind
            for idx, item in enumerate(value):
                cls._write_hdf5_node(grp, f"item_{idx:08d}", item)
            return

        if isinstance(value, (np.ndarray, np.generic)):
            arr = np.asarray(value)
            ds = parent.create_dataset(name, data=arr, **cls._gzip_kwargs(arr))
            ds.attrs["node_type"] = "ndarray"
            return

        # bool before int: bool is a subclass of int
        for py_type, np_type, node_type in (
            (bool, np.bool_, "scalar_bool"),
            (int, np.int64, "scalar_int"),
            (float, np.float64, "scalar_float"),
        ):
            if isinstance(value, py_type):
                ds = parent.create_dataset(name, data=np_type(value))
                ds.attrs["node_type"] = node_type
                return

        if isinstance(value, str):
            ds = parent.create_dataset(name, data=np.array(value, dtype=h5py.string_dtype(encoding="utf-8")))
            ds.attrs["node_type"] = "scalar_str"
            return

        raise TypeError(f"Unsupported value type in posterior bundle: {type(value)!r}")

    @staticmethod
    def _compact_scalar_sequence(value):
        """Return a storable array for a homogeneous scalar sequence."""
        if not value or not all(
            isinstance(item, (bool, int, float, np.bool_, np.integer, np.floating))
            for item in value
        ):
            return None
        return np.asarray(value)

    @classmethod
    def _read_hdf5_node(cls, parent, name):
        """Read one recursively serialized Python value from an HDF5 group.

        Parameters
        ----------
        parent : h5py.Group or h5py.File
            HDF5 group containing the node.
        name : str
            Name of the child dataset or group to read.
        """
        node = parent[name]
        if isinstance(node, h5py.Dataset):
            node_type = cls._node_type(node, "ndarray")
            if node_type == "scalar_str":
                return node.asstr()[()]
            value = node[()]
            if node_type == "scalar_bool":
                return bool(value)
            if node_type == "scalar_int":
                return int(value)
            if node_type == "scalar_float":
                return float(value)
            if node_type == "list_array":
                return np.asarray(value).tolist()
            if node_type == "tuple_array":
                return tuple(np.asarray(value).tolist())
            return np.asarray(value)

        node_type = cls._node_type(node, "")
        if node_type == "none":
            return None
        if node_type == "dict":
            out = {}
            for item_name in sorted(node.keys()):
                item_grp = node[item_name]
                key = cls._read_hdf5_node(item_grp, "key")
                out[str(key)] = cls._read_hdf5_node(item_grp, "value")
            return out
        if node_type == "list":
            return [cls._read_hdf5_node(node, item_name) for item_name in sorted(node.keys())]
        if node_type == "tuple":
            return tuple(cls._read_hdf5_node(node, item_name) for item_name in sorted(node.keys()))
        raise TypeError(f"Unsupported HDF5 node type in posterior bundle: {node_type!r}")

    @staticmethod
    def _write_array_group(parent, values: dict[str, Any]) -> None:
        """Write an array mapping as compressed HDF5 datasets.

        Parameters
        ----------
        parent : h5py.Group
            HDF5 group to receive one dataset per entry.
        values : dict[str, Any]
            Arrays keyed by dataset name (e.g. posterior sample sites).
        """
        for name, value in values.items():
            arr = np.asarray(value)
            parent.create_dataset(str(name), data=arr, **JAXSEDFit._gzip_kwargs(arr))

    @classmethod
    def _posterior_bundle_path(cls, path: str | Path | None, object_id: str) -> Path:
        """Resolve an output directory or explicit HDF5 path.

        Parameters
        ----------
        path : str or pathlib.Path, optional
            Output directory or explicit ``.h5`` path; defaults to ``"."``.
            Missing directories are created.
        object_id : str
            Object identifier used for the ``<object_id>_samples.h5`` name.
        """
        resolved = Path("." if path is None else path)
        if resolved.suffix == cls._POSTERIOR_BUNDLE_SUFFIX:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            return resolved
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved / f"{object_id}_samples{cls._POSTERIOR_BUNDLE_SUFFIX}"

    def save(self, output_dir: str | Path | None = None, *, _state: _FitState | None = None) -> Path:
        """Serialize config and resume-ready posterior samples to HDF5.

        Deterministic model evaluations and cached predictive products are not
        persisted. They are regenerated on demand after :meth:`load`.

        Parameters
        ----------
        output_dir : str or pathlib.Path, optional
            Output directory or explicit ``*_samples.h5`` file path.
        _state : _FitState, optional
            Internal fit-state override used by :class:`FitResult`.

        Returns
        -------
        pathlib.Path
            Path to the written HDF5 posterior bundle.
        """
        state = self._ensure_fit_state() if _state is None else _state
        out = self._posterior_bundle_path(output_dir, self.config.observation.object_id)
        samples = self._resume_samples(state)

        with h5py.File(out, "w") as h5f:
            h5f.attrs["posterior_bundle_format"] = "jaxsedfit_samples_meta_v2"
            h5f.attrs["time_averaged_width"] = "s_mean"
            self._write_hdf5_node(h5f, "config", serialize_config(self.config))
            self._write_hdf5_node(h5f, "mw_ebv", self.context.mw_ebv)
            samples_grp = h5f.create_group("samples")
            self._write_array_group(samples_grp, samples)
            if (state.approx_result or {}).get("method") == "laplace":
                self._write_hdf5_node(h5f, "linearized_laplace", state.approx_result)
            if state.map_result and "starts" in state.map_result:
                self._write_hdf5_node(h5f, "map_starts", {
                    "starts": state.map_result["starts"], "best_start": state.map_result["best_start"]
                })
            if isinstance(state.nuts_result, dict):
                diagnostics = {
                    key: state.nuts_result[key]
                    for key in (
                        "mass_matrix_structure",
                        "max_tree_depth",
                        "transition_diagnostics",
                        "metric_diagnostics",
                        "reparameterized_sites",
                    )
                    if key in state.nuts_result
                }
                self._write_hdf5_node(h5f, "nuts_diagnostics", diagnostics)
        state.path = out
        return out

    def _resume_samples(self, state: _FitState) -> dict[str, np.ndarray]:
        """Keep only posterior sites required to reproduce model predictions."""
        samples = {k: np.asarray(v) for k, v in (state.samples or {}).items()}
        if not samples:
            return samples
        latent_names = None
        require_all_latents = False
        if isinstance(state.nuts_result, Mapping):
            mcmc = state.nuts_result.get("mcmc")
            latent_values = getattr(getattr(mcmc, "last_state", None), "z", None)
            if isinstance(latent_values, Mapping):
                require_all_latents = True
                latent_names = set(latent_values)
                for physical_name, auxiliary_name in state.nuts_result.get(
                    "reparameterized_sites", {}
                ).items():
                    latent_names.discard(auxiliary_name)
                    latent_names.add(physical_name)
        if latent_names is None:
            try:
                traced_names = set(
                    _trace_latent_values(self._model, self.config.inference.seed)
                )
            except Exception as exc:
                raise RuntimeError(
                    "Could not identify active model sites for a resume-ready "
                    "posterior bundle."
                ) from exc
            # Legacy bundles may already be missing a latent site. Retain every
            # available latent while still discarding deterministics.
            latent_names = traced_names.intersection(samples)
        missing = latent_names.difference(samples)
        if require_all_latents and missing:
            raise ValueError(
                "Posterior samples lack active model sites required for resume: "
                f"{sorted(missing)}"
            )
        return {name: samples[name] for name in samples if name in latent_names}

    @staticmethod
    def _resolve_posterior_path(path: str | Path | None = None) -> Path:
        """Resolve a saved HDF5 posterior path or unique posterior in a directory.


        Parameters
        ----------
        path : str or pathlib.Path, optional
            Bundle file, or a directory containing exactly one
            ``*_samples.h5`` file; defaults to the current directory.
        """
        if path is None:
            path = "."
        resolved = Path(path)
        if resolved.is_dir():
            matches = sorted(resolved.glob("*_samples.h5"))
            if not matches:
                raise FileNotFoundError(f"No *_samples.h5 file found under: {resolved}")
            if len(matches) > 1:
                raise FileNotFoundError(
                    f"Multiple *_samples.h5 files found under: {resolved}. "
                    "Pass an explicit posterior file path."
                )
            resolved = matches[0]
        if not resolved.exists():
            raise FileNotFoundError(f"Posterior bundle not found: {resolved}")
        return resolved

    @classmethod
    def load(cls, path: str | Path | None = None) -> "JAXSEDFit":
        """Load a posterior bundle written by :meth:`save`.

        Parameters
        ----------
        path
            Path to a ``*_samples.h5`` file, or a directory containing exactly
            one such file. Defaults to the current directory.

        Returns
        -------
        JAXSEDFit
            A configured fitter with posterior samples restored from disk.
            Predictive products from legacy bundles are restored when present;
            compact bundles regenerate them on demand.
        """
        posterior_path = cls._resolve_posterior_path(path)
        with h5py.File(posterior_path, "r") as h5f:
            if "samples" not in h5f or "config" not in h5f:
                raise ValueError(f"Unsupported posterior bundle schema: {posterior_path}")
            width_site = h5f.attrs.get("time_averaged_width")
            payload = {
                "config": cls._read_hdf5_node(h5f, "config"),
                "summary": cls._read_hdf5_node(h5f, "summary") if "summary" in h5f else None,
                "mw_ebv": cls._read_hdf5_node(h5f, "mw_ebv") if "mw_ebv" in h5f else None,
                "samples": {k: np.asarray(h5f["samples"][k][()]) for k in h5f["samples"].keys()},
                "predictive": (
                    {k: np.asarray(h5f["predictive"][k][()]) for k in h5f["predictive"].keys()}
                    if "predictive" in h5f
                    else None
                ),
                "linearized_laplace": (
                    cls._read_hdf5_node(h5f, "linearized_laplace") if "linearized_laplace" in h5f else None
                ),
                "nuts_diagnostics": (
                    cls._read_hdf5_node(h5f, "nuts_diagnostics")
                    if "nuts_diagnostics" in h5f
                    else None
                ),
            }
        if not isinstance(payload, dict) or "config" not in payload:
            raise ValueError(f"Unsupported posterior bundle schema: {posterior_path}")

        config = payload["config"]
        if not isinstance(config, FitConfig):
            config.get("inference", {}).pop("map_screen_starts", None)
            # Fixed-floor diagnostics in older bundles used the same site names.
            # Invalidate them and regenerate predictions from the original draws.
            noise = config.get("likelihood", {})
            retired = ("reference_spectrum_floor", "reference_photometry_floor", "reference_agn_floor")
            fixed_diagnostics = any(key in noise for key in retired)
            if fixed_diagnostics:
                for key in retired:
                    noise.pop(key, None)
                payload["predictive"] = None
                payload["summary"] = None
                samples = payload.get("samples") or {}
                for group in ("sed", "spectroscopy", "joint"):
                    for key in ("chi2", "reduced_chi2", "n_eff", "chi2_ref", "reduced_chi2_ref", "n_ref"):
                        samples.pop(f"{group}_{key}", None)
            # Older fits only applied the mean width to the five SDSS bands.
            # The marker distinguishes an older W1-only fit (no width was
            # sampled) from a new mean-flux fit missing its required draws.
            photometry = config.get("photometry")
            samples = payload["samples"]
            old_width = "s_sdss" in samples
            if photometry and (old_width or fixed_diagnostics or (width_site is None and "s_mean" not in samples)):
                flags = photometry.get("time_averaged")
                names = photometry["filter_names"]
                if flags is None and (old_width or fixed_diagnostics):
                    flags = [True] * len(names)
                if flags is not None:
                    old_filters = {f"{band}_sdss" for band in "ugriz"}
                    photometry["time_averaged"] = [
                        flag and name in old_filters for flag, name in zip(flags, names, strict=True)
                    ]
            for key in ("samples", "predictive", "summary"):
                sites = payload.get(key)
                if isinstance(sites, dict) and "s_sdss" in sites:
                    if "s_mean" in sites:
                        raise ValueError("Posterior contains two mean-flux width sites.")
                    sites["s_mean"] = sites.pop("s_sdss")
            config = fit_config_from_mapping(config)
        fitter = cls(config)
        samples = payload.get("samples")
        fitter.samples = None if samples is None else {k: np.asarray(v) for k, v in samples.items()}
        predictive = payload.get("predictive")
        fitter.predictive = None if predictive is None else {k: np.asarray(v) for k, v in predictive.items()}
        fitter.nuts_result = payload.get("nuts_diagnostics")
        if payload.get("linearized_laplace") is not None:
            fitter._ensure_fit_state().approx_result = payload["linearized_laplace"]
        fitter._saved_summary = payload.get("summary")
        fitter._loaded_posterior_path = posterior_path
        return fitter

    load_from_samples = load

    @classmethod
    def load_result(cls, path: str | Path | None = None) -> FitResult:
        """Load a posterior bundle and wrap it in a :class:`FitResult`.

        Parameters
        ----------
        path : str or pathlib.Path, optional
            Bundle file, or a directory containing exactly one
            ``*_samples.h5`` file; defaults to the current directory.
        """
        fitter = cls.load(path)
        return fitter._make_result(
            method="loaded",
            path=getattr(fitter, "_loaded_posterior_path", None),
            summary=getattr(fitter, "_saved_summary", None),
        )

    def plot_sed(
        self,
        output_path: str | Path | None = None,
        posterior: str = "latest",
        show: bool = False,
        annotate_band_names: bool = True,
        title: str | None = None,
        plot_residual: bool = True,
        rest_frame: bool = False,
    ):
        """Plot the fitted SED using the package plotting helper.

        Parameters
        ----------
        output_path : str or pathlib.Path, optional
            File path for saving the figure. If omitted, the figure is returned
            without writing to disk.
        posterior : {"latest"}, optional
            Posterior selection passed to :meth:`predict`.
        show : bool, optional
            If True, display the Matplotlib figure interactively.
        annotate_band_names : bool, optional
            If True, label observed photometric points with their filter names.
        title : str, optional
            Optional title for the SED panel.
        plot_residual : bool, optional
            If True, draw the standardized photometric residual panel.
        rest_frame : bool, optional
            If True, plot rest-frame wavelengths using the posterior median
            redshift, falling back to the configured value. Flux stays in observed mJy.

        Returns
        -------
        matplotlib.figure.Figure
            The generated SED figure.
        """
        from ..plotting.sed import plot_fit_sed

        return plot_fit_sed(
            self,
            output_path=output_path,
            posterior=posterior,
            show=show,
            annotate_band_names=annotate_band_names,
            title=title,
            plot_residual=plot_residual,
            rest_frame=rest_frame,
        )

    def plot_corner(
        self,
        output_path: str | Path | None = None,
        params: list[str] | tuple[str, ...] | None = None,
        max_params: int | None = 12,
        labels: dict[str, str] | list[str] | tuple[str, ...] | None = None,
        truths: dict[str, float | None] | list[float | None] | tuple[float | None, ...] | None = None,
        show: bool = False,
        **corner_kwargs,
    ):
        """Plot scalar posterior samples with the corner package.

        Parameters
        ----------
        output_path : str or pathlib.Path, optional
            File path for saving the corner plot.
        params : sequence of str, optional
            Posterior sample names to include. If omitted, scalar sample sites
            are selected automatically.
        max_params : int, optional
            Maximum number of automatically selected parameters to plot.
        labels : mapping or sequence, optional
            Axis labels keyed by parameter name, or labels in the same order as
            ``params``.
        truths : mapping or sequence, optional
            Reference values to draw on the corner plot.
        show : bool, optional
            If True, display the figure interactively.
        **corner_kwargs : dict
            Additional keyword arguments forwarded to ``corner.corner``.
        """
        from ..plotting.sed import plot_corner

        return plot_corner(
            self,
            output_path=output_path,
            params=params,
            max_params=max_params,
            labels=labels,
            truths=truths,
            show=show,
            **corner_kwargs,
        )

    def plot_trace(
        self,
        output_path: str | Path | None = None,
        params: list[str] | tuple[str, ...] | None = None,
        max_params: int | None = 12,
        show: bool = False,
    ):
        """Plot scalar posterior sample traces, preserving chains when available.

        Parameters
        ----------
        output_path : str or pathlib.Path, optional
            File path for saving the trace plot.
        params : sequence of str, optional
            Posterior sample names to include. If omitted, scalar sample sites
            are selected automatically.
        max_params : int, optional
            Maximum number of automatically selected parameters to plot.
        show : bool, optional
            If True, display the figure interactively.
        """
        from ..plotting.sed import plot_trace

        return plot_trace(
            self,
            output_path=output_path,
            params=params,
            max_params=max_params,
            show=show,
        )

    @staticmethod
    def _posterior_median_array(value: Any) -> np.ndarray:
        """Return a median predictive array over the leading sample axis.

        Parameters
        ----------
        value : object
            Scalar or array-like posterior predictive value.
        """
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 0 or arr.size == 0:
            return arr
        return np.nanmedian(arr, axis=0)

    @staticmethod
    def _mjy_to_rest_flambda_1e17(wave_obs: np.ndarray, flux_mjy: np.ndarray, redshift: float) -> np.ndarray:
        """Convert observed-frame mJy to rest-frame f_lambda units.

        Parameters
        ----------
        wave_obs : numpy.ndarray
            Observed-frame wavelengths in Angstrom.
        flux_mjy : numpy.ndarray
            Observed flux density in mJy, broadcastable to ``wave_obs``.
        redshift : float
            Redshift used for the rest-frame conversion.
        """
        wave_obs = np.asarray(wave_obs, dtype=float)
        flux_mjy = np.asarray(flux_mjy, dtype=float)
        c_ang_s = 2.99792458e18
        flam_obs_cgs = flux_mjy * 1.0e-26 * c_ang_s / np.clip(wave_obs**2, 1.0e-30, None)
        return flam_obs_cgs * (1.0 + float(redshift)) / 1.0e-17

    @staticmethod
    def _obs_flambda_to_rest_flambda_1e17(flux_lambda_obs: np.ndarray, redshift: float) -> np.ndarray:
        """Convert observed-frame W/m^2/Angstrom to rest-frame f_lambda units.

        Parameters
        ----------
        flux_lambda_obs : numpy.ndarray
            Observed-frame flux density in W/m^2/Angstrom.
        redshift : float
            Redshift used for the rest-frame conversion.
        """
        flux_lambda_obs = np.asarray(flux_lambda_obs, dtype=float)
        return flux_lambda_obs * 1.0e3 * (1.0 + float(redshift)) / 1.0e-17

    def _sdss_psf_photometry_for_spectral_plot(
        self,
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Return valid SDSS PSF photometry in the plotting API's AB units.

        The model context stores the photometry used by the fit in mJy,
        including any configured Milky Way dereddening.  The shared
        PyQSOFit-style spectral plotter instead accepts ``psf_mags`` and
        ``psf_mag_errs``, so convert only native ugriz PSF measurements and
        retain their canonical band order.
        """
        photometry = getattr(self.config, "photometry", None)
        if photometry is None or getattr(photometry, "photometry_method", None) is None:
            return [], np.asarray([], dtype=float), np.asarray([], dtype=float)

        filter_names = np.asarray(getattr(photometry, "filter_names", []), dtype=object)
        methods = np.asarray(photometry.photometry_method, dtype=object)
        fluxes = np.asarray(getattr(self.context, "fluxes", []), dtype=float)
        errors = np.asarray(getattr(self.context, "errors", []), dtype=float)
        data_mask = np.asarray(
            getattr(self.context, "data_mask", np.ones(fluxes.shape, dtype=bool)),
            dtype=bool,
        )
        sizes = {filter_names.size, methods.size, fluxes.size, errors.size, data_mask.size}
        if len(sizes) != 1:
            raise ValueError("Photometry metadata and model-context arrays must have matching lengths.")

        bands: list[str] = []
        magnitudes: list[float] = []
        magnitude_errors: list[float] = []
        for band in ("u", "g", "r", "i", "z"):
            matches = np.flatnonzero(
                (filter_names == f"{band}_sdss")
                & (methods == "psf")
            )
            if matches.size > 1:
                raise ValueError(
                    f"Expected at most one PSF measurement for filter '{band}_sdss'; "
                    f"found {matches.size}."
                )
            if matches.size == 0:
                continue
            idx = int(matches[0])
            flux_mjy = float(fluxes[idx])
            error_mjy = float(errors[idx])
            if (
                not data_mask[idx]
                or not np.isfinite(flux_mjy)
                or not np.isfinite(error_mjy)
                or flux_mjy <= 0.0
                or error_mjy <= 0.0
            ):
                continue
            bands.append(band)
            magnitudes.append(-2.5 * np.log10(flux_mjy * 1.0e-26) - 48.60)
            magnitude_errors.append((2.5 / np.log(10.0)) * error_mjy / flux_mjy)

        return (
            bands,
            np.asarray(magnitudes, dtype=float),
            np.asarray(magnitude_errors, dtype=float),
        )

    def plot_spectrum(
        self,
        spectrum_index: int = 0,
        posterior: str = "latest",
        show_nebular_lines: bool = False,
        show_plot: bool = True,
        plot_residual: bool = True,
        plot_legend: bool = True,
        ylims: tuple[float, float] | None = None,
        **kwargs,
    ):
        """Plot the joint spectral fit and its component decomposition.

        Parameters
        ----------
        spectrum_index : int, optional
            Index of the spectrum to plot when multiple spectra are fitted.
        posterior : {"latest"}, optional
            Posterior selection passed to :meth:`predict`.
        show_nebular_lines : bool, optional
            If True, overlay the native jaxsedfit nebular-line diagnostic in
            addition to the shared spectral line model.
        show_plot : bool, optional
            If True, display the Matplotlib figure interactively.
        plot_residual : bool, optional
            If True, draw ``(data - model) / uncertainty`` below the spectrum.
        plot_legend : bool, optional
            If True, draw the component legend.
        ylims : tuple of float, optional
            Override the upper limit of 1.1 times the observed 99th percentile.
            Triangles indicate peaks above the automatic limit.
        **kwargs : dict
            Additional keyword arguments forwarded to the spectrum plotting
            function.
        """
        if self.context.spec_wave_obs.size == 0:
            raise RuntimeError("No spectroscopy data are available to plot.")
        from ..plotting.spectral import plot_fig

        configured_custom_components = tuple(
            getattr(getattr(self.config, "agn", None), "custom_components", ())
            or ()
        )
        custom_component_return_sites = tuple(
            site_name
            for custom_component in configured_custom_components
            for site_name in (
                f"spectral_{custom_component.deterministic_site_name}",
                str(custom_component.deterministic_site_name),
            )
        )
        pred = self.predict(
            posterior=posterior,
            extra_return_sites=custom_component_return_sites,
        )
        index = np.asarray(self.context.spec_spectrum_index, dtype=int)
        selected = (index == int(spectrum_index)) & np.asarray(self.context.spec_mask, dtype=bool)
        if not np.any(selected):
            raise ValueError(f"No valid spectral pixels found for spectrum_index={spectrum_index}.")

        z = float(self.config.observation.redshift)
        wave_obs = np.asarray(self.context.spec_wave_obs, dtype=float)[selected]
        wave_rest = wave_obs / (1.0 + z)
        flux_rest = self._mjy_to_rest_flambda_1e17(
            wave_obs,
            np.asarray(self.context.spec_fluxes, dtype=float)[selected],
            z,
        )
        err_rest = self._mjy_to_rest_flambda_1e17(
            wave_obs,
            np.asarray(self.context.spec_errors, dtype=float)[selected],
            z,
        )
        # One value per spectrum, or a single value (possibly a length-1 array) shared by all.
        spectrum_scale = np.ravel(np.asarray(self._posterior_median_array(pred.get("spectrum_scale_fit", 1.0)), dtype=float))
        scale_factor = float(spectrum_scale[int(spectrum_index)] if spectrum_scale.size > 1 else spectrum_scale[0])
        capture_fraction = np.ravel(
            np.asarray(self._posterior_median_array(pred.get("spectrum_host_capture_fraction", 1.0)), dtype=float)
        )
        host_capture = float(capture_fraction[int(spectrum_index)] if capture_fraction.size > 1 else capture_fraction[0])

        def component(name: str, apply_scale: bool = True) -> np.ndarray:
            """Return one posterior-median spectral component on the rest grid.

            Parameters
            ----------
            name : str
                Predictive site name of the spectral component.
            apply_scale : bool, optional
                If True, multiply by the fitted spectrum scale factor.
            """
            if name not in pred:
                return np.zeros_like(wave_rest)
            comp_mjy = self._posterior_median_array(pred[name])[selected]
            if apply_scale:
                comp_mjy = scale_factor * comp_mjy
            return self._mjy_to_rest_flambda_1e17(wave_obs, comp_mjy, z)

        def obs_sed_component(name: str, multiplier: float = 1.0) -> np.ndarray:
            """Return one posterior-median observed SED component on the spectrum grid.

            Parameters
            ----------
            name : str
                Predictive site name of the observed SED component.
            multiplier : float, optional
                Extra multiplicative factor applied with the spectrum scale.
            """
            if name not in pred or "obs_wave" not in pred:
                return np.zeros_like(wave_rest)
            source_wave = np.asarray(self._posterior_median_array(pred["obs_wave"]), dtype=float)
            source_flux = np.asarray(self._posterior_median_array(pred[name]), dtype=float)
            if source_wave.size == 0 or source_flux.size != source_wave.size:
                return np.zeros_like(wave_rest)
            flux_lambda = np.interp(wave_obs, source_wave, source_flux, left=0.0, right=0.0)
            return self._obs_flambda_to_rest_flambda_1e17(scale_factor * multiplier * flux_lambda, z)

        def keep_component(arr: np.ndarray) -> bool:
            """Return True for finite, nonzero component arrays worth plotting.


            Parameters
            ----------
            arr : numpy.ndarray
                Component flux array on the plot wavelength grid.
            """
            finite = np.asarray(arr, dtype=float)
            finite = finite[np.isfinite(finite)]
            return finite.size > 0 and float(np.nanmax(np.abs(finite))) > 0.0

        def draw_scale(n_draws: int) -> np.ndarray:
            """Return one spectrum-scale factor per posterior draw.

            Parameters
            ----------
            n_draws : int
                Number of posterior draws to return scale factors for.
            """
            raw = np.asarray(pred.get("spectrum_scale_fit", scale_factor), dtype=float)
            if raw.ndim == 0:
                return np.full(n_draws, float(raw), dtype=float)
            if raw.shape[0] == n_draws:
                if raw.ndim > 1 and raw.shape[-1] > 1:
                    return np.asarray(raw[:, int(spectrum_index)], dtype=float)
                return np.asarray(raw.reshape(n_draws, -1)[:, 0], dtype=float)
            return np.full(n_draws, scale_factor, dtype=float)

        def band_from_draws(draws: np.ndarray | None) -> tuple[np.ndarray, np.ndarray] | None:
            """Return 16-84% bands for posterior draws on the plot wavelength grid.


            Parameters
            ----------
            draws : numpy.ndarray or None
                Component draws with shape ``(n_draws, n_pixels)``.
            """
            if draws is None:
                return None
            arr = np.asarray(draws, dtype=float)
            if arr.ndim != 2 or arr.shape[1] != wave_rest.size or arr.size == 0:
                return None
            return tuple(np.nanpercentile(arr, [16.0, 84.0], axis=0))

        def spectrum_draws(name: str, apply_scale: bool = True) -> np.ndarray | None:
            """Return spectral-component posterior draws in qsofit rest-frame units.

            Parameters
            ----------
            name : str
                Predictive site name of the spectral component.
            apply_scale : bool, optional
                If True, multiply by the fitted spectrum scale factor.
            """
            if name not in pred:
                return None
            arr = np.asarray(pred[name], dtype=float)
            if arr.ndim == 1:
                if arr.shape[0] == selected.shape[0]:
                    draws = arr[None, selected]
                elif arr.shape[0] == wave_rest.size:
                    draws = arr[None, :]
                else:
                    return None
            elif arr.ndim >= 2 and arr.shape[-1] == selected.shape[0]:
                draws = arr.reshape((-1, arr.shape[-1]))[:, selected]
            elif arr.ndim >= 2 and arr.shape[-1] == wave_rest.size:
                draws = arr.reshape((-1, arr.shape[-1]))
            else:
                return None
            if apply_scale:
                draws = draw_scale(draws.shape[0])[:, None] * draws
            return self._mjy_to_rest_flambda_1e17(wave_obs[None, :], draws, z)

        def obs_sed_draws(name: str, multiplier: float = 1.0) -> np.ndarray | None:
            """Return observed-SED posterior draws interpolated to the spectrum grid.

            Parameters
            ----------
            name : str
                Predictive site name of the observed SED component.
            multiplier : float, optional
                Extra multiplicative factor applied with the spectrum scale.
            """
            if name not in pred or "obs_wave" not in pred:
                return None
            source_wave = np.asarray(self._posterior_median_array(pred["obs_wave"]), dtype=float)
            source_flux = np.asarray(pred[name], dtype=float)
            if source_wave.ndim != 1 or source_wave.size == 0:
                return None
            if source_flux.ndim == 1:
                flux_draws = source_flux[None, :]
            elif source_flux.ndim >= 2:
                flux_draws = source_flux.reshape((-1, source_flux.shape[-1]))
            else:
                return None
            if flux_draws.shape[-1] != source_wave.size:
                return None
            interp_draws = np.vstack([
                np.interp(wave_obs, source_wave, draw, left=0.0, right=0.0)
                for draw in flux_draws
            ])
            scaled = draw_scale(interp_draws.shape[0])[:, None] * float(multiplier) * interp_draws
            return self._obs_flambda_to_rest_flambda_1e17(scaled, z)

        plotter = SimpleNamespace()
        plotter.z = z
        plotter.wave = wave_rest
        plotter.flux = flux_rest
        plotter.err = err_rest
        plotter.wave_prereduced = wave_rest
        plotter.flux_prereduced = flux_rest
        plotter.err_prereduced = err_rest
        plotter.model_total = component("pred_spectrum_fluxes", apply_scale=False)
        # Standardize residuals with the likelihood's effective sigma (errors plus fitted jitter).
        plotter.err_effective = (
            component("spectrum_sigma_tot", apply_scale=False) if "spectrum_sigma_tot" in pred else err_rest
        )
        spec_host_component = component("spec_host_model_fluxes")
        plotter.host = (
            spec_host_component
            if keep_component(spec_host_component)
            else obs_sed_component("host_obs_sed", multiplier=host_capture)
        )
        spec_disk_component = component("spec_disk_model_fluxes")
        disk_component = spec_disk_component if keep_component(spec_disk_component) else obs_sed_component("disk_obs_sed")
        plotter.f_pl_model = disk_component if keep_component(disk_component) else component("spectral_continuum_model")
        plotter.f_pl_model_intrinsic = plotter.f_pl_model
        plotter.f_fe_mgii_model = component("spectral_feii_model")
        plotter.f_fe_balmer_model = np.zeros_like(wave_rest)
        # The high-order Balmer series is broad-line emission, so the plot draws it with the
        # broad and total lines instead of with the Balmer continuum.
        series_component = component("spectral_balmer_series_model")
        series_draws = spectrum_draws("spectral_balmer_series_model")

        def with_series(draws, sign):
            """Add (sign 1) or remove (sign -1) the high-order Balmer series draws."""
            if draws is None or series_draws is None:
                return draws
            return draws + sign * series_draws

        plotter.f_bc_model = component("spectral_balmer_model") - series_component
        spectral_line_site = "spectral_line_model_aperture" if "spectral_line_model_aperture" in pred else "spectral_line_model"
        plotter.f_line_model = component(spectral_line_site) + series_component
        spectral_broad_line_site = "spectral_line_model_broad"
        spectral_narrow_line_site = (
            "spectral_line_model_narrow_aperture"
            if "spectral_line_model_narrow_aperture" in pred
            else "spectral_line_model_narrow"
        )
        broad_line_component = component(spectral_broad_line_site) + series_component
        narrow_line_component = component(spectral_narrow_line_site)
        spec_torus_component = component("spec_torus_model_fluxes")
        custom_components = {
            "jaxsedfit_torus": spec_torus_component if keep_component(spec_torus_component) else obs_sed_component("torus_obs_sed"),
            "jaxsedfit_host_dust": obs_sed_component("dust_obs_sed", multiplier=host_capture),
            "jaxsedfit_sed_balmer": obs_sed_component("balmer_obs_sed"),
        }
        custom_component_sites = {}
        for custom_component in configured_custom_components:
            component_name = str(custom_component.output_name)
            deterministic_name = str(custom_component.deterministic_site_name)
            site_name = next(
                (
                    candidate
                    for candidate in (
                        f"spectral_{deterministic_name}",
                        deterministic_name,
                    )
                    if candidate in pred
                ),
                None,
            )
            if site_name is None:
                continue
            custom_components[component_name] = component(site_name)
            custom_component_sites[component_name] = site_name
        if show_nebular_lines:
            custom_components["jaxsedfit_nebular_lines"] = obs_sed_component("nebular_lines_obs_sed")
        plotter.custom_components = {
            name: model for name, model in custom_components.items() if keep_component(model)
        }
        plotter.qso = (
            plotter.f_pl_model
            + sum(plotter.custom_components.values(), np.zeros_like(wave_rest))
            + plotter.f_fe_mgii_model
            + plotter.f_bc_model
            + plotter.f_line_model
        )
        pred_bands = {}
        total_band = band_from_draws(spectrum_draws("pred_spectrum_fluxes", apply_scale=False))
        if total_band is not None:
            pred_bands["total_model"] = total_band
        host_draw_values = (
            spectrum_draws("spec_host_model_fluxes")
            if keep_component(spec_host_component)
            else obs_sed_draws("host_obs_sed", multiplier=host_capture)
        )
        host_band = band_from_draws(host_draw_values)
        if host_band is not None:
            pred_bands["host"] = host_band
        if keep_component(disk_component):
            disk_draw_values = spectrum_draws("spec_disk_model_fluxes") if keep_component(spec_disk_component) else obs_sed_draws("disk_obs_sed")
        else:
            disk_draw_values = spectrum_draws("spectral_continuum_model")
        disk_band = band_from_draws(disk_draw_values)
        if disk_band is not None:
            pred_bands["PL"] = disk_band
            pred_bands["PL_intrinsic"] = disk_band
        for key, site, series_sign in (
            ("FeII", "spectral_feii_model", 0),
            ("Balmer_cont", "spectral_balmer_model", -1),
            ("lines", spectral_line_site, 1),
        ):
            band = band_from_draws(with_series(spectrum_draws(site), series_sign))
            if band is not None:
                pred_bands[key] = band
        torus_draw_values = spectrum_draws("spec_torus_model_fluxes") if keep_component(spec_torus_component) else obs_sed_draws("torus_obs_sed")
        custom_draws = {
            "jaxsedfit_torus": torus_draw_values,
            "jaxsedfit_host_dust": obs_sed_draws("dust_obs_sed", multiplier=host_capture),
            "jaxsedfit_sed_balmer": obs_sed_draws("balmer_obs_sed"),
        }
        if show_nebular_lines:
            custom_draws["jaxsedfit_nebular_lines"] = obs_sed_draws("nebular_lines_obs_sed")
        custom_draws.update(
            {
                component_name: spectrum_draws(site_name)
                for component_name, site_name in custom_component_sites.items()
            }
        )
        for name, draws in custom_draws.items():
            if name in plotter.custom_components:
                band = band_from_draws(draws)
                if band is not None:
                    pred_bands[name] = band
        plotter.f_poly_model = np.ones_like(wave_rest)
        plotter.custom_line_components = {
            name: model
            for name, model in (
                ("broad_lines", broad_line_component),
                ("narrow_lines", narrow_line_component),
            )
            if keep_component(model)
        }
        for name, site, series_sign in (
            ("broad_lines", spectral_broad_line_site, 1),
            ("narrow_lines", spectral_narrow_line_site, 0),
        ):
            if name in plotter.custom_line_components:
                band = band_from_draws(with_series(spectrum_draws(site), series_sign))
                if band is not None:
                    pred_bands[name] = band
        plotter.pred_bands = pred_bands
        psf_bands, psf_mags, psf_mag_errs = self._sdss_psf_photometry_for_spectral_plot()
        plotter.use_psf_phot = bool(psf_bands)
        plotter.psf_bands = psf_bands
        plotter.psf_mags = psf_mags
        plotter.psf_mag_errs = psf_mag_errs
        plotter.psf_model = np.array([])
        plotter.host_psf = np.array([])
        plotter.scale_psf = 1.0
        plotter.eta_psf = 1.0
        plotter.save_fig = False
        plotter.output_path = "."
        plotter.filename = str(self.config.observation.object_id)
        plotter.verbose = False
        plotter.line_component_amp_median = self._posterior_median_array(pred.get("spectral_line_amp_per_component", []))
        plotter.line_component_mu_median = self._posterior_median_array(pred.get("spectral_line_mu_per_component", []))
        plotter.line_component_sig_median = self._posterior_median_array(pred.get("spectral_line_sig_per_component", []))
        plotter.tied_line_meta = {"names": [""] * len(np.atleast_1d(plotter.line_component_amp_median))}

        plot_fig(
            plotter,
            plot_legend=plot_legend,
            ylims=ylims,
            plot_residual=plot_residual,
            show_plot=show_plot,
            **kwargs,
        )
        return getattr(plotter, "fig", None)
