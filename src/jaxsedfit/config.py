"""Fit configuration dataclasses.

:class:`FitConfig` collects the data (:class:`PhotometryData`,
:class:`SpectroscopyData`, :class:`Observation`), the model settings
(:class:`GalaxyConfig`, :class:`AGNConfig`, :class:`NebularConfig`), the priors, the
likelihood and inference settings, and the output options. It also holds the
serialization to and from plain mappings used by saved fits and the CLI.
"""

from __future__ import annotations

from collections.abc import Sequence as SequenceABC
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import numpyro.distributions as dist

from .spectral_contract import SpectrumConfig
from .spectral_reparameterization import TruncatedLogNormal


@dataclass
class Observation:
    """Observation-level metadata for one fitted source."""
    redshift: float
    object_id: str = "result"
    redshift_mode: str = "fixed"
    redshift_err: float = 0.0
    ra: float | None = None
    dec: float | None = None
    apply_mw_deredden: bool = False

    @property
    def fits_redshift(self) -> bool:
        """Return True when redshift is inferred rather than fixed."""
        return str(self.redshift_mode).lower() == "fit"

    def validate(self) -> None:
        """Normalize and validate the redshift fitting mode."""
        mode = str(self.redshift_mode).lower()
        if mode not in {"fixed", "fit"}:
            raise ValueError("observation.redshift_mode must be either 'fixed' or 'fit'.")
        if not np.isfinite(float(self.redshift)) or float(self.redshift) <= 0.0:
            raise ValueError(
                "observation.redshift must be finite and strictly positive; "
                "a source at z=0 requires an explicit distance, which jaxsedfit "
                "does not currently accept."
            )
        if not np.isfinite(float(self.redshift_err)) or float(self.redshift_err) < 0.0:
            raise ValueError("observation.redshift_err must be finite and non-negative.")
        self.redshift_mode = mode


@dataclass
class PhotometryData:
    """Observed photometric measurements and associated metadata.

    ``photometry_method`` records the measurement semantics and controls how
    the optional host-capture model is applied. ``profile``, ``auto``,
    ``model``, ``cmodel``, and ``petrosian`` are treated as total-flux
    measurements and receive the full host model. ``psf``, ``aperture``, and
    ``fiber`` measurements use their PSF/aperture scale to estimate captured
    host light. If a non-total measurement has no usable spatial scale, the
    model infers an independent host-capture fraction on ``[0, 1]`` instead of
    assuming total host capture. ``catalog``, ``unknown``, and missing labels
    use the same scale-based behavior when a spatial scale is supplied, and are
    treated as total-flux measurements when none is. Use ``psf`` for point-source/PSF-like
    measurements, ``profile`` for profile-fit photometry, ``aperture`` for
    explicit fixed apertures, ``auto`` for Kron/AUTO-like photometry,
    ``model``/``cmodel``/``petrosian`` for extended-source model measurements,
    and ``catalog`` only when the catalog flux semantics are not known.
    """
    filter_names: Sequence[str]
    fluxes: Sequence[float]
    errors: Sequence[float]
    is_upper_limit: Sequence[bool] | None = None
    psf_fwhm_arcsec: Sequence[float | None] | None = None
    aperture_diameter_arcsec: Sequence[float | None] | None = None
    photometry_method: Sequence[str | None] | None = None

    def validate(self) -> None:
        """Validate array lengths for one photometry payload."""
        n = len(self.filter_names)
        if len(self.fluxes) != n or len(self.errors) != n:
            raise ValueError("Photometry arrays must have the same length as filter_names.")
        if self.is_upper_limit is not None and len(self.is_upper_limit) != n:
            raise ValueError("is_upper_limit must match filter_names length.")
        if self.psf_fwhm_arcsec is not None and len(self.psf_fwhm_arcsec) != n:
            raise ValueError("psf_fwhm_arcsec must match filter_names length.")
        if self.aperture_diameter_arcsec is not None and len(self.aperture_diameter_arcsec) != n:
            raise ValueError("aperture_diameter_arcsec must match filter_names length.")
        if self.photometry_method is not None and len(self.photometry_method) != n:
            raise ValueError("photometry_method must match filter_names length.")
        if self.photometry_method is not None:
            allowed_methods = {
                "aperture",
                "auto",
                "catalog",
                "cmodel",
                "fiber",
                "model",
                "petrosian",
                "profile",
                "psf",
                "unknown",
            }
            normalized_methods: list[str | None] = []
            for method in self.photometry_method:
                if method is None:
                    normalized_methods.append(None)
                    continue
                normalized = str(method).strip().lower()
                if normalized not in allowed_methods:
                    allowed = ", ".join(sorted(allowed_methods))
                    raise ValueError(f"Unknown photometry_method '{method}'. Allowed metadata labels: {allowed}.")
                normalized_methods.append(normalized)
            self.photometry_method = normalized_methods


@dataclass
class SpectroscopyData:
    """Observed spectral measurements on an observed-frame wavelength grid.

    ``aperture_diameter_arcsec`` and ``psf_fwhm_arcsec`` describe the fiber or
    slit and the seeing. With the host capture model on, the extended host and
    the AGN narrow lines enter the spectrum with the fraction of their light
    that falls in the aperture after the seeing blur. With only one of the two
    given, that one sets the capture radius.

    ``flux_calibration`` says how the spectrum was flux calibrated when both
    the aperture and the seeing are given. ``"point_source"`` (default) is the
    SDSS, BOSS and DESI convention: standard stars observed through the same
    fibers correct the fiber loss of a point source, so the AGN enters at full
    flux and the host at its captured fraction divided by the point-source
    fraction. ``"aperture"`` means the flux in the aperture without any loss
    correction, so the AGN also enters with its point-source fraction.
    """
    wave_obs: Sequence[float]
    fluxes: Sequence[float]
    errors: Sequence[float]
    mask: Sequence[bool] | None = None
    instrument: str | None = None
    aperture_diameter_arcsec: float | None = None
    psf_fwhm_arcsec: float | None = None
    flux_calibration: str = "point_source"
    epoch_mjd: float | None = None
    resolving_power: float | None = None

    def validate(self) -> None:
        """Validate array lengths for one spectrum payload."""
        n = len(self.wave_obs)
        if len(self.fluxes) != n or len(self.errors) != n:
            raise ValueError("Spectroscopy arrays must have the same length as wave_obs.")
        if self.mask is not None and len(self.mask) != n:
            raise ValueError("spectroscopy mask must match wave_obs length.")
        if self.resolving_power is not None and (
            not np.isfinite(float(self.resolving_power)) or float(self.resolving_power) <= 0.0
        ):
            raise ValueError("spectroscopy resolving_power must be positive and finite.")
        if str(self.flux_calibration).lower() not in ("point_source", "aperture"):
            raise ValueError("spectroscopy flux_calibration must be 'point_source' or 'aperture'.")


@dataclass
class FilterCurve:
    """One explicit filter transmission curve."""
    name: str
    wave: Sequence[float]
    transmission: Sequence[float]
    effective_wavelength: float | None = None


@dataclass
class FilterSet:
    """Filter configuration used to construct synthetic photometry."""
    curves: Sequence[FilterCurve] = field(default_factory=list)


FEII_TEMPLATE_NAME = "jaxqsofit"
# Built-in K-component Fe II basis learned from DESI spectra (see FeIITemplate).
# The single-template Fe II model (the composite, or inline lumin) is deprecated.
FEII_DESI_NMF_BASIS_NAME = "desi_nmf"
FEII_BUILTIN_TEMPLATE_NAMES = (FEII_TEMPLATE_NAME, FEII_DESI_NMF_BASIS_NAME)
_REMOVED_FEII_TEMPLATE_NAMES = ("BruhweilerVerner08",)


def _check_feii_template_name(name: str) -> None:
    """Raise a clear error for a removed built-in Fe II template name.

    Parameters
    ----------
    name : str
        ``FeIITemplate.name`` of a template given without inline arrays.
    """
    if str(name) in _REMOVED_FEII_TEMPLATE_NAMES:
        raise ValueError(
            f"The Fe II template {name!r} was removed. The only built-in Fe II template is now "
            f"{FEII_TEMPLATE_NAME!r} (the jaxqsofit UV + optical composite); drop "
            "agn.feii_template.name to use it, or pass inline agn.feii_template wave/lumin arrays. "
            "Results saved with the old template need an earlier jaxsedfit release."
        )
    if str(name) not in FEII_BUILTIN_TEMPLATE_NAMES:
        raise ValueError(
            f"Unsupported Fe II template {name!r}. Provide inline agn.feii_template "
            f"wave/lumin (or wave/basis) arrays or use a built-in template: "
            f"{', '.join(repr(n) for n in FEII_BUILTIN_TEMPLATE_NAMES)}."
        )


def validate_feii_basis(wave, basis, mean_weights=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Check a K-component Fe II basis and return it as float arrays.

    Parameters
    ----------
    wave : array_like
        Rest-frame wavelengths, shape (n,), positive, finite and increasing.
    basis : array_like
        Basis spectra, shape (K, n), finite and nonnegative, each with some
        positive flux.
    mean_weights : array_like or None
        Positive finite reference weights, shape (K,). None gives equal
        weights.

    Returns
    -------
    tuple of numpy.ndarray
        ``wave`` (n,), ``basis`` (K, n) and ``mean_weights`` (K,), with the
        mean weights normalized to sum to one.
    """
    wave = np.asarray(wave, dtype=float)
    basis = np.asarray(basis, dtype=float)
    if wave.ndim != 1 or wave.size < 2 or not np.all(np.isfinite(wave)) or np.any(wave <= 0.0):
        raise ValueError("Fe II basis wave must hold at least 2 positive finite wavelengths.")
    if np.any(np.diff(wave) <= 0.0):
        raise ValueError("Fe II basis wave must be strictly increasing.")
    if basis.ndim != 2 or basis.shape[1] != wave.size or basis.shape[0] < 1:
        raise ValueError(f"Fe II basis must have shape (K, {wave.size}) to match wave; got {basis.shape}.")
    if not np.all(np.isfinite(basis)) or np.any(basis < 0.0):
        raise ValueError("Fe II basis spectra must be finite and nonnegative.")
    if np.any(np.max(basis, axis=1) <= 0.0):
        raise ValueError("Every Fe II basis spectrum must have some positive flux.")
    n_basis = basis.shape[0]
    if mean_weights is None:
        weights = np.full(n_basis, 1.0 / n_basis)
    else:
        weights = np.asarray(mean_weights, dtype=float)
        if weights.shape != (n_basis,) or not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError(f"Fe II basis mean_weights must hold {n_basis} positive finite values.")
        weights = weights / np.sum(weights)
    return wave, basis, weights


@dataclass
class FeIITemplate:
    """Fe II template configuration or inline template data.

    Without inline arrays, ``name`` selects a built-in template:

    - ``"desi_nmf"``: the DESI Fe II basis, K spectra learned (masked NMF) from
      Kurucz line-model fits of DESI quasar spectra; the metal blend (Fe II,
      Fe III, Ti II and Cr II) is treated as one "Fe II" component. No template
      enters it, so it is zero outside its learned rest range
      (``resources/templates/feii_desi_nmf.npz``, key ``learned_range``). The
      file shipped now is PRELIMINARY (K = 4, 1306-7721 Å; use it over about
      2000-4000 Å, its optical Fe II is too weak and it has spurious peaks below 1600 Å).
    - ``"jaxqsofit"`` (the current default, deprecated): the jaxqsofit
      (PyQSOFit) composite of the Vestergaard & Wilkes (2001), Salviander et al.
      (2007) and Tsuzuki et al. (2006) UV template and the Boroson & Green
      (1992) optical template. Fitting with it, or with an inline single
      ``lumin`` template, raises a DeprecationWarning.

    With inline arrays ``name`` is only a label. Give either ``lumin`` (one
    template, shape (n,)) or ``basis`` (K basis spectra, shape (K, n)) on the
    rest-frame vacuum wavelength grid ``wave`` (increasing). Basis spectra are
    nonnegative f_lambda shapes with an intrinsic width of about 900 km/s,
    like the composite. ``mean_weights`` (K,) are the typical positive
    weights of the basis spectra; they define the reference shape (the
    summed basis at these weights, used for photometry-only fits and at zero
    basis logits) and default to equal weights. ``wavelength_unit`` is
    required for inline ``wave`` values. Supported values are ``angstrom``,
    ``nm``, and ``micron`` (plus common aliases).
    """
    name: str = FEII_TEMPLATE_NAME
    wave: Sequence[float] | None = None
    lumin: Sequence[float] | None = None
    wavelength_unit: str | None = None
    basis: Sequence[Sequence[float]] | None = None
    mean_weights: Sequence[float] | None = None


@dataclass
class EmissionLineTemplate:
    """Emission-line template tables with explicit inline wavelength units."""
    wave: Sequence[float] | None = None
    lumin_blagn: Sequence[float] | None = None
    lumin_sy2: Sequence[float] | None = None
    lumin_liner: Sequence[float] | None = None
    wavelength_unit: str | None = None


@dataclass
class GalaxyConfig:
    """Host-galaxy model, SSP provenance, cosmology, and wavelength-grid settings.

    ``ssp_imf`` and ``ssp_metallicity_coordinate`` describe the already-built
    library at ``dsps_ssp_fn``; they do not regenerate or transform that file.
    The IMF declaration selects the matching stellar surviving-mass
    calibration used to convert between formed and surviving mass. That DSPS
    calibration follows FSPS. An SSP file built from another library (for
    example BC03) can carry its own ``ssp_surviving_mstar`` dataset, shape
    (n_met, n_age), which then replaces the IMF calibration.
    """
    fit_host: bool = True
    fit_host_kinematics: bool = False
    host_sfh_model: str = "delayed"
    dsps_ssp_fn: str = "tempdata.h5"
    # The public DSPS FSPS-v3.2 SSP artifact recommended by jaxsedfit is
    # generated with the FSPS default IMF (imf_type=2; Kroupa 2001).
    ssp_imf: str = "kroupa_2001"
    ssp_metallicity_coordinate: str = "absolute_log10_z"
    ssp_solar_metallicity: float = 0.019
    # Rest-frame FWHM resolution of the SSP templates (MILES-based FSPS: 2.5 A).
    # Subtracted in quadrature from the host broadening on spectra with a
    # resolving power; None ignores the template resolution.
    ssp_template_fwhm_angstrom: float | None = 2.5
    # GRAHSP-like default: use one solar-metallicity SSP and the same
    # metallicity for the stellar and nebular components. Explicit host or
    # nebular metallicity priors can still turn this into one shared sampled Z.
    stellar_metallicity: float = 0.019
    stellar_metallicity_scatter: float = 0.0
    tie_stellar_nebular_metallicity: bool = True
    rest_wave_min: float = 100.0
    rest_wave_max: float = 3.0e6
    n_wave: int = 1024
    tau_host_prior_scale: float = 0.5
    # SFH prior for the delayed and delayed_burst host models. "age_tau" (default): the
    # GRAHSP-like priors on age and tau. "ssfr_uniform": uniform in log10 sSFR (current SFR
    # per formed stellar mass, yr^-1) within ssfr_prior_range, with tau solved from it, so the
    # prior on the reported sSFR is flat instead of implied by the age and tau priors.
    sfh_prior: str = "age_tau"
    ssfr_prior_range: tuple[float, float] = (-14.0, -8.0)
    # Galaxy (host-screen) attenuation curve. "grahsp" (default): the GRAHSP broken power
    # law. "noll2009": Calzetti with a 2175 A bump times (lambda/5500 A)^delta (Noll et al.
    # 2009), the bump strength tied to delta by Kriek & Conroy (2013), so delta (site
    # "dust_delta") is the one extra parameter; ebv_gal stays an E(B-V). AGN light sees the
    # host screen through this curve and its own screen (ebv_agn) through the GRAHSP curve.
    attenuation_curve: str = "grahsp"
    # Birth clouds: stars younger than ``nebular.young_age_cut_myr`` and the nebular emission
    # see an extra screen, so their total E(B-V) is ebv_gal / old_to_young_ebv_ratio; ebv_gal
    # stays the screen of the older stars (and the host screen seen by the AGN). 0.44 is the
    # Calzetti et al. (2000) stellar-to-gas ratio.
    differential_attenuation: bool = False
    old_to_young_ebv_ratio: float = 0.44
    sfh_n_steps: int = 64
    sfh_t_min_gyr: float = 0.01
    cosmology_h0: float = 70.0
    cosmology_om0: float = 0.3
    # Host-galaxy dust energy balance only. AGN torus emission is modeled by the
    # empirical AGN component, not by adding AGN-absorbed luminosity here.
    use_energy_balance: bool = True
    dust_model: str = "dale2014"
    dust_alpha: float = 2.0
    dust_umin: float = 1.0

    def validate(self) -> None:
        """Validate the internal Angstrom wavelength grid and SFH grid."""
        supported_imfs = {"chabrier_2003", "salpeter_1955", "kroupa_2001", "van_dokkum_2008"}
        self.ssp_imf = str(self.ssp_imf).strip().lower()
        if self.ssp_imf not in supported_imfs:
            supported = ", ".join(sorted(supported_imfs))
            raise ValueError(f"galaxy.ssp_imf must be one of: {supported}.")
        supported_coordinates = {"absolute_log10_z", "log10_z_over_zsun"}
        self.ssp_metallicity_coordinate = str(self.ssp_metallicity_coordinate).strip().lower()
        if self.ssp_metallicity_coordinate not in supported_coordinates:
            supported = ", ".join(sorted(supported_coordinates))
            raise ValueError(f"galaxy.ssp_metallicity_coordinate must be one of: {supported}.")
        if not np.isfinite(float(self.ssp_solar_metallicity)) or float(self.ssp_solar_metallicity) <= 0.0:
            raise ValueError("galaxy.ssp_solar_metallicity must be positive and finite.")
        if self.ssp_template_fwhm_angstrom is not None and (
            not np.isfinite(float(self.ssp_template_fwhm_angstrom)) or float(self.ssp_template_fwhm_angstrom) <= 0.0
        ):
            raise ValueError("galaxy.ssp_template_fwhm_angstrom must be positive and finite, or None.")
        if not np.isfinite(float(self.stellar_metallicity)) or float(self.stellar_metallicity) <= 0.0:
            raise ValueError("galaxy.stellar_metallicity must be positive and finite.")
        if not np.isfinite(float(self.stellar_metallicity_scatter)) or float(self.stellar_metallicity_scatter) < 0.0:
            raise ValueError("galaxy.stellar_metallicity_scatter must be non-negative and finite (dex).")
        if not np.isfinite(float(self.rest_wave_min)) or float(self.rest_wave_min) <= 0.0:
            raise ValueError("galaxy.rest_wave_min must be positive and finite (Angstrom).")
        if not np.isfinite(float(self.rest_wave_max)) or float(self.rest_wave_max) <= float(self.rest_wave_min):
            raise ValueError("galaxy.rest_wave_max must be finite and greater than rest_wave_min (Angstrom).")
        if int(self.n_wave) < 2:
            raise ValueError("galaxy.n_wave must be at least 2.")
        self.sfh_prior = str(self.sfh_prior).strip().lower()
        if self.sfh_prior not in {"age_tau", "ssfr_uniform"}:
            raise ValueError("galaxy.sfh_prior must be one of: 'age_tau', 'ssfr_uniform'.")
        lo, hi = (float(v) for v in self.ssfr_prior_range)
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ValueError("galaxy.ssfr_prior_range must be finite (lo, hi) with lo < hi (log10 yr^-1).")
        if self.sfh_prior == "ssfr_uniform" and str(self.host_sfh_model).strip().lower() == "diffstar":
            raise ValueError("galaxy.sfh_prior='ssfr_uniform' applies to the delayed and delayed_burst SFHs, not diffstar.")
        self.attenuation_curve = str(self.attenuation_curve).strip().lower()
        if self.attenuation_curve not in {"grahsp", "noll2009"}:
            raise ValueError("galaxy.attenuation_curve must be one of: 'grahsp', 'noll2009'.")
        if not 0.0 < float(self.old_to_young_ebv_ratio) <= 1.0:
            raise ValueError("galaxy.old_to_young_ebv_ratio must be in (0, 1].")
        self.dust_model = str(self.dust_model).strip().lower()
        if self.dust_model not in {"dale2014", "dl07"}:
            raise ValueError("galaxy.dust_model must be one of: 'dale2014', 'dl07'.")
        if not np.isfinite(float(self.dust_umin)) or not 0.1 <= float(self.dust_umin) <= 25.0:
            raise ValueError("galaxy.dust_umin must be between 0.1 and 25.")
        if int(self.sfh_n_steps) < 2:
            raise ValueError("galaxy.sfh_n_steps must be at least 2.")
        if not np.isfinite(float(self.sfh_t_min_gyr)) or float(self.sfh_t_min_gyr) <= 0.0:
            raise ValueError("galaxy.sfh_t_min_gyr must be positive and finite.")


@dataclass
class NebularConfig:
    """CIGALE/GRAHSP-style host-galaxy nebular emission configuration."""
    enabled: bool = True
    emission: bool = True
    logU: float = -2.0
    zgas: float | None = 0.019
    ne: float = 100.0
    f_esc: float = 0.0
    f_dust: float = 0.0
    lines_width: float = 300.0
    young_age_cut_myr: float = 10.0

    def validate(self) -> None:
        """Validate nebular-emission parameters and physical fractions."""
        if self.zgas is not None and (not np.isfinite(float(self.zgas)) or float(self.zgas) <= 0.0):
            raise ValueError("nebular.zgas must be a positive finite metallicity when set.")
        if not np.isfinite(float(self.logU)):
            raise ValueError("nebular.logU must be finite.")
        if not np.isfinite(float(self.ne)) or float(self.ne) <= 0.0:
            raise ValueError("nebular.ne must be positive and finite.")
        if not np.isfinite(float(self.lines_width)) or float(self.lines_width) < 0.0:
            raise ValueError("nebular.lines_width must be finite and non-negative.")
        if not np.isfinite(float(self.young_age_cut_myr)) or float(self.young_age_cut_myr) < 0.0:
            raise ValueError("nebular.young_age_cut_myr must be finite and non-negative.")
        if not 0.0 <= float(self.f_esc) <= 1.0:
            raise ValueError("nebular.f_esc must be between 0 and 1.")
        if not 0.0 <= float(self.f_dust) <= 1.0:
            raise ValueError("nebular.f_dust must be between 0 and 1.")
        if float(self.f_esc) + float(self.f_dust) > 1.0:
            raise ValueError("nebular.f_esc + nebular.f_dust must be <= 1.")


@dataclass
class AGNConfig:
    """AGN component configuration, templates, and fixed branch settings."""
    fit_agn: bool = True
    use_powerlaw_disk: bool = True
    feii_template: FeIITemplate = field(default_factory=FeIITemplate)
    emission_line_template: EmissionLineTemplate = field(default_factory=EmissionLineTemplate)
    agn_type: int = 1
    fit_feii: bool = False
    fit_feii_broadening: bool = False
    fit_balmer_continuum: bool = False
    fit_lines: bool = True
    tied_lines: bool = True
    use_smart_line_priors: bool = True
    fit_spectrum_tilt: bool = False
    line_flux_scale_mjy: float = 1.0
    # Velocity margin [km/s] around the spectral coverage used to activate
    # spectral Fe II / line-table coverage ranges and to bookkeep the native SED
    # lines replaced by the spectral model. Whether an emission line reaches the
    # photometry as a fitted line or as an extrapolated template line is decided
    # by whether half of its profile falls on valid (unmasked) pixels, without
    # this margin.
    line_coverage_margin_kms: float = 3000.0
    # Rest-frame range [A] that fixes the tied-line set instead of each spectrum's
    # coverage; lines the spectra do not cover are then masked (zero amplitude), so
    # objects at different redshifts share one model structure (see fit_batch).
    line_activation_rest: tuple[float, float] | None = None
    include_elg_narrow_lines: bool = False
    include_high_ionization_lines: bool = False
    line_table: Sequence[Any] | None = None
    broadening_convolution: str = "fft"
    feature_grid_size: int = 2048
    custom_components: Sequence[Any] | None = None
    custom_line_components: Sequence[Any] | None = None
    components: Sequence[Any] | None = None

    def __post_init__(self) -> None:
        """Normalize nested template sections."""
        from .spectral_custom_components import (
            CustomComponentSpec,
            CustomLineComponentSpec,
            SpectralComponentSpec,
        )

        def restore(items, cls, marker):
            return tuple(
                cls.from_state(item)
                if isinstance(item, Mapping) and item.get(marker)
                else item
                for item in (items or ())
            )

        self.custom_components = restore(
            self.custom_components, CustomComponentSpec, "__custom_component__"
        )
        self.custom_line_components = restore(
            self.custom_line_components,
            CustomLineComponentSpec,
            "__custom_line_component__",
        )
        self.components = restore(
            self.components, SpectralComponentSpec, "__spectral_component__"
        )
        self.feii_template = _coerce_dataclass(FeIITemplate, self.feii_template)
        self.emission_line_template = _coerce_dataclass(EmissionLineTemplate, self.emission_line_template)
        method = str(self.broadening_convolution).lower()
        if method not in {"fft", "direct"}:
            raise ValueError("AGNConfig.broadening_convolution must be 'fft' or 'direct'.")
        self.broadening_convolution = method
        if int(self.feature_grid_size) < 256:
            raise ValueError("AGNConfig.feature_grid_size must be at least 256.")
        self.feature_grid_size = int(self.feature_grid_size)
        if self.line_activation_rest is not None:
            lo, hi = (float(v) for v in self.line_activation_rest)
            if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 < lo < hi):
                raise ValueError("AGNConfig.line_activation_rest must be an increasing pair of positive wavelengths.")
            self.line_activation_rest = (lo, hi)

    def validate(self) -> None:
        """Validate inline template units and array shapes."""
        allowed_units = {"angstrom", "angstroms", "aa", "a", "nm", "nanometer", "nanometers", "um", "micron", "microns"}
        if self.feii_template.wave is None and str(self.feii_template.name) in _REMOVED_FEII_TEMPLATE_NAMES:
            _check_feii_template_name(self.feii_template.name)
        for label, template in (("feii_template", self.feii_template), ("emission_line_template", self.emission_line_template)):
            unit = None if template.wavelength_unit is None else str(template.wavelength_unit).strip().lower()
            if template.wave is not None and unit is None:
                raise ValueError(f"agn.{label}.wavelength_unit is required when inline wave values are provided.")
            if unit is not None and unit not in allowed_units:
                allowed = "angstrom, nm, micron"
                raise ValueError(f"agn.{label}.wavelength_unit must be one of: {allowed}.")
            if template.wave is not None:
                wave = np.asarray(template.wave, dtype=float)
                min_size = 2 if label == "feii_template" else 1
                if wave.ndim != 1 or wave.size < min_size or not np.all(np.isfinite(wave)) or np.any(wave <= 0.0):
                    raise ValueError(f"agn.{label}.wave must contain at least {min_size} positive finite wavelength value(s).")
            if label == "feii_template" and template.wave is not None:
                if template.basis is not None:
                    if template.lumin is not None:
                        raise ValueError("Give agn.feii_template.lumin or agn.feii_template.basis, not both.")
                    validate_feii_basis(template.wave, template.basis, template.mean_weights)
                elif template.lumin is None or len(template.lumin) != len(template.wave):
                    raise ValueError("agn.feii_template.lumin must match feii_template.wave.")
                elif template.mean_weights is not None:
                    raise ValueError("agn.feii_template.mean_weights needs agn.feii_template.basis.")
            if label == "feii_template" and template.wave is None and (
                template.basis is not None or template.mean_weights is not None
            ):
                raise ValueError("agn.feii_template.basis and mean_weights need inline wave values.")
            if label == "emission_line_template" and template.wave is not None:
                for field_name in ("lumin_blagn", "lumin_sy2", "lumin_liner"):
                    values = getattr(template, field_name)
                    if values is None or len(values) != len(template.wave):
                        raise ValueError(f"agn.emission_line_template.{field_name} must match emission_line_template.wave.")


@dataclass
class LikelihoodConfig:
    """Likelihood and extra model-mismatch configuration."""
    systematics_width: float = 0.10
    fit_systematics_width: bool = True
    systematics_width_prior_scale: float = 0.10
    agn_systematics_width: float = 0.0
    fit_agn_systematics_width: bool = True
    agn_systematics_width_prior_scale: float = 0.20
    # Robust default for heterogeneous broadband catalogues. The Gaussian
    # family remains available as an explicit override.
    likelihood_family: str = "student_t"
    student_t_df: float = 5.0
    variability_uncertainty: bool = True
    agn_nev: float = 0.1
    attenuation_model_uncertainty: bool = False
    lyman_break_uncertainty: bool = False
    # Aperture capture of the extended host (see ``PhotometryData`` and
    # ``SpectroscopyData``). It has an effect only when the data carry aperture,
    # PSF or partial-photometry metadata.
    use_host_capture_model: bool = True
    use_fast_photometry_projection: bool = True
    use_local_line_photometry: bool = True
    local_nebular_line_uncertainty_dex: float = 0.3
    use_fixed_local_line_cache: bool = True
    fixed_local_line_cache_n_width: int = 256
    fixed_local_line_cache_min_width_kms: float = 1.0
    fixed_local_line_cache_max_width_kms: float = 100000.0
    use_redshift_projection_cache: bool = True
    redshift_projection_n_grid: int = 128
    redshift_projection_sigma: float = 6.0
    # Photo-z fits: tabulate the IGM transmission on this many redshifts over the projection
    # range and interpolate, instead of evaluating the full Lyman-series model every step
    # (it only feeds the local-line photometry; the continuum projection cache already holds
    # the IGM). 0 evaluates the exact model every step.
    igm_redshift_table_n_grid: int = 2048
    spectrum_student_t_df: float = 5.0
    fit_spectrum_scale: bool | None = None
    spectrum_scale_prior_sigma_dex: float = 0.1
    # AGN variability model shared by the photometry and the spectra. Every AGN
    # part except the narrow lines varies; the galaxy (stars, nebular emission,
    # dust) does not. One log amplitude ln A per epoch, defined at the rest-frame
    # pivot, drives all parts.
    #
    # - Disk: the log flux ratio is ln A * (lambda_rest / pivot)**(-index), so
    #   a brighter state is also a bluer state. The index is 0.5 by default,
    #   matching the structure-function wavelength dependence (MacLeod+2010,
    #   SF ~ lambda^-0.48) and the Wilhite+2005 composite difference spectrum.
    # - Broad lines, Fe II, Balmer continuum and torus: the log flux ratio is
    #   eta * ln A, with eta the responsivity relative to the 5100 A continuum
    #   (the reverberation-mapping convention). Broad-line pixels and bands use
    #   the family of their rest wavelength: "broad_uv" below 2000 A (C IV,
    #   C III], Ly alpha), "broad_mgii" from 2000 to 3500 A, "broad_balmer" above.
    #   ``agn_variability_responsivity`` maps each part to the (mean, sigma) of a
    #   Normal prior truncated to [0, 1.5]. The means follow two-epoch SDSS
    #   ensemble slopes (Huang+2025, ApJ 994, 183, 24,847 DR7/DR16 quasars) and
    #   reverberation campaigns. The widths cover the spread between studies and
    #   the decline of the responsivity with luminosity (Huang+2025, Table 3).
    #     broad_uv 0.4 +- 0.2: C IV 0.36 +- 0.01 (Huang+2025), 0.36 from the
    #       intrinsic Baldwin effect (Kinney+1990), 0.73 (Kong+2006).
    #     broad_mgii 0.45 +- 0.2: 0.45 (Huang+2025), 0.46 (Zhu+2017),
    #       0.47 (Yang+2020), 0.35-0.58 (Homan+2020).
    #     broad_balmer 0.65 +- 0.2: H beta 0.60 and H alpha 0.78 (Huang+2025),
    #       H beta 0.53-0.65 in NGC 5548 (Gilbert & Peterson 2003), 0.69
    #       (Goad+2004), photoionization 0.64/0.52 (Korista & Goad 2004).
    #     feii 0.4 +- 0.2: optical Fe II varies with 50-75% of the H beta
    #       amplitude (Vestergaard & Peterson 2005; Barth+2013), about 90% in
    #       NLS1s (Hu+2015); Kokubo+2014 adopt 0.2.
    #     balmer_continuum 0.6 +- 0.2: varies like the Balmer lines (Kokubo+2014;
    #       Patel+2025); the BLR diffuse continuum responds from about half the
    #       H beta radius (Chelouche+2019).
    #     torus 0.3 +- 0.2: no direct measurement. Hot dust lags the optical by
    #       tens to hundreds of days (Koshida+2014) and smooths the variations,
    #       so the dust emission follows a coadd or spectrum epoch only weakly.
    #
    # The photometric variance term adds nev * (sum over parts of response *
    # part_flux)**2 in each band, the per-band marginal of the same model used
    # for the spectra, with bands treated as independent epochs (catalog coadds
    # from different surveys).
    agn_variability_pivot_rest_a: float = 5100.0
    agn_variability_index: float = 0.5
    agn_variability_responsivity: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "broad_uv": (0.4, 0.2),
            "broad_mgii": (0.45, 0.2),
            "broad_balmer": (0.65, 0.2),
            "feii": (0.4, 0.2),
            "balmer_continuum": (0.6, 0.2),
            "torus": (0.3, 0.2),
        }
    )
    # The index and the responsivities are sampled only when the spectral
    # variability term is on (photometry alone barely constrains them);
    # otherwise they are fixed at their prior means.
    fit_agn_variability_index: bool = True
    agn_variability_index_prior_sigma: float = 0.2
    fit_agn_variability_responsivity: bool = True
    # Per-spectrum AGN variability relative to the photometry. When enabled,
    # each spectrum gets its own ln A_i, applied to the AGN parts as above;
    # the host and the narrow lines are not rescaled. ``ln A_i`` has a Normal
    # prior with width sqrt(ln(1 + nev)) from the Simm+2016 luminosity relation
    # (``agn_nev`` cap), unless ``spectrum_agn_variability_prior_sigma_dex``
    # sets a fixed width.
    fit_spectrum_agn_variability: bool = False
    spectrum_agn_variability_prior_sigma_dex: float | None = None

@dataclass
class InferenceConfig:
    """Inference settings for every fitting method.

    ``method`` selects the inference path (see the "Inference methods" docs page):

    - ``"map"`` (alias ``"optax"``): staged MAP optimization (``map_steps``,
      ``learning_rate``, ``staged_map``). Returns one point.
    - ``"laplace"``: MAP, then a Gaussian at the MAP with the inverse Hessian as
      covariance (in unconstrained space). Returns ``num_samples`` draws.
    - ``"svi"``: MAP, then a Gaussian variational fit started at the MAP
      (``svi_steps``, ``svi_learning_rate``, ``svi_num_particles``,
      ``svi_full_rank``). Returns ``num_samples`` draws.
    - ``"nuts"``: NUTS sampling (``num_warmup``, ``num_samples``, ``num_chains`` and
      the NUTS settings below).
    - ``"map+nuts"`` (alias ``"optax+nuts"``, the default): MAP, then NUTS started
      from the MAP.
    - ``"ns"``: nested sampling (the ``ns_*`` settings).

    ``dense_mass="blocks"`` adapts dense covariance only within physically
    related groups (host/SFH/dust energy balance, AGN continuum, torus, and—
    when present—spectral lines and Fe/Balmer emission). This captures the
    strongest posterior correlations without the adaptation and linear-algebra
    cost of one global dense matrix. Boolean values remain available as
    explicit NumPyro global dense (``True``) and diagonal (``False``)
    overrides, and explicit NumPyro block lists are accepted. A separate
    warmup tree-depth ceiling can cap adaptation
    independently of retained draws; by default the two limits match.
    NUTS also uses an exact, posterior-preserving sampler coordinate for the
    observed spectral-continuum normalization by default. An exact
    coordinate leaves the priors, likelihood, and predictions unchanged.
    Active detailed-spectrum Fe II and Balmer-continuum Normal/LogNormal priors use
    exact standard-Normal NUTS coordinates by default. Their public posterior
    names and physical values are unchanged. With ``nuts_gradient_callback`` (the
    default), NUTS calls a separately compiled gradient of the potential instead of
    compiling the gradient inside its loops.
    """
    method: str = "optax+nuts"
    learning_rate: float = 5e-3
    map_steps: int = 1500
    staged_map: bool = True
    staged_steps: int | None = None
    plot_init: bool = False
    num_warmup: int = 200
    num_samples: int = 200
    num_chains: int = 1
    target_accept_prob: float = 0.85
    dense_mass: bool | str | list[tuple[str, ...]] = "blocks"
    max_tree_depth: int = 8
    warmup_max_tree_depth: int | None = None
    reparameterize_normalizations: bool = True
    reparameterize_spectral_features: bool = True
    use_map_init: bool = True
    # NUTS gets the potential's value and gradient from one separately compiled call
    # instead of compiling the gradient inside its loops: much less compile time and
    # memory for large (joint) models, for a few percent slower sampling.
    nuts_gradient_callback: bool = True
    svi_steps: int = 2000
    svi_learning_rate: float | None = None
    svi_num_particles: int = 4
    svi_full_rank: bool = True
    ns_num_live_points: int | None = None
    ns_max_samples: int | None = None
    ns_dlogz: float | None = None
    ns_resamples: int | None = None
    ns_difficult_model: bool = False
    ns_parameter_estimation: bool = False
    ns_num_parallel_workers: int | None = None
    ns_init_efficiency_threshold: float | None = None
    ns_max_likelihood_evals: int | None = None
    ns_efficiency_threshold: float | None = None
    seed: int = 0


@dataclass
class OutputConfig:
    """Plotting and persistence defaults."""
    output_dir: str = "."
    fig_path: str | None = None
    result_path: str | None = None
    plot_fig: bool = False
    save_fig: bool = False
    save_result: bool = False
    show_plot: bool = False
    plot_init: bool = False


def _scalar_or_list(value: Any) -> Any:
    """Convert scalar array-like distribution parameters into plain Python values.


    Parameters
    ----------
    value : object
        NumPyro distribution parameter, scalar, or array-like value to
        serialize.
    """
    arr = np.asarray(value)
    if arr.shape == ():
        return float(arr)
    return arr.tolist()


def _numpyro_distribution_to_mapping(value: Any) -> dict[str, Any] | None:
    """Convert supported NumPyro distributions into the model prior schema.

    Parameters
    ----------
    value : object
        Candidate NumPyro distribution instance. Unsupported non-distribution
        objects return ``None``.
    """
    if isinstance(value, TruncatedLogNormal):
        return {
            "dist": "TruncatedLogNormal",
            "loc": _scalar_or_list(value.loc),
            "scale": _scalar_or_list(value.scale),
            "high": _scalar_or_list(value.high),
        }
    module = getattr(value.__class__, "__module__", "")
    if not module.startswith("numpyro.distributions"):
        return None

    name = value.__class__.__name__
    if name in {"Normal", "LogNormal"}:
        return {
            "dist": name,
            "loc": _scalar_or_list(value.loc),
            "scale": _scalar_or_list(value.scale),
        }
    if name == "TwoSidedTruncatedDistribution":
        base = value.base_dist
        if base.__class__.__name__ == "Normal":
            return {
                "dist": "TruncatedNormal",
                "loc": _scalar_or_list(base.loc),
                "scale": _scalar_or_list(base.scale),
                "low": _scalar_or_list(value.low),
                "high": _scalar_or_list(value.high),
            }
    if name in {"LeftTruncatedDistribution", "RightTruncatedDistribution"}:
        base = value.base_dist
        if base.__class__.__name__ == "Normal":
            return {
                "dist": "TruncatedNormal",
                "loc": _scalar_or_list(base.loc),
                "scale": _scalar_or_list(base.scale),
                "low": _scalar_or_list(getattr(value, "low", -np.inf)),
                "high": _scalar_or_list(getattr(value, "high", np.inf)),
            }
    if name == "TruncatedNormal":
        return {
            "dist": name,
            "loc": _scalar_or_list(value.loc),
            "scale": _scalar_or_list(value.scale),
            "low": _scalar_or_list(value.low),
            "high": _scalar_or_list(value.high),
        }
    if name == "HalfNormal":
        return {"dist": name, "scale": _scalar_or_list(value.scale)}
    if name == "StudentT":
        return {
            "dist": "student_t",
            "df": _scalar_or_list(value.df),
            "loc": _scalar_or_list(value.loc),
            "scale": _scalar_or_list(value.scale),
        }
    if name == "Uniform":
        return {
            "dist": "uniform",
            "low": _scalar_or_list(value.low),
            "high": _scalar_or_list(value.high),
        }
    if name == "Exponential":
        rate = _scalar_or_list(value.rate)
        return {"dist": "exponential", "scale": 1.0 / rate if np.isscalar(rate) else (1.0 / np.asarray(rate)).tolist()}
    raise TypeError(f"Unsupported NumPyro prior distribution: {name}")


def _mapping_to_numpyro_distribution(value: Mapping[str, Any]) -> dist.Distribution:
    """Restore a distribution from a legacy serialized prior mapping."""
    family = str(value.get("dist", value.get("family", ""))).lower()
    if family in {"normal", "gaussian"}:
        scale = value.get("scale", 1.0)
        # scale = 0 marks a placeholder prior that ``inject_default_custom_component_priors``
        # replaces with a flux-scaled width; NumPyro >= 0.22 validates arguments by default.
        placeholder = np.all(np.asarray(scale, dtype=float) == 0.0)
        return dist.Normal(value.get("loc", 0.0), scale, validate_args=False if placeholder else None)
    if family in {"truncatednormal", "truncated_normal", "truncnormal", "truncnorm"}:
        return dist.TruncatedNormal(
            value.get("loc", 0.0), value.get("scale", 1.0),
            low=value.get("low", -np.inf), high=value.get("high", np.inf),
        )
    if family in {"lognormal", "log-normal", "log_normal"}:
        return dist.LogNormal(value.get("loc", 0.0), value.get("scale", 1.0))
    if family == "truncatedlognormal":
        return TruncatedLogNormal(value.get("loc", 0.0), value.get("scale", 1.0), value.get("high", np.inf))
    if family in {"halfnormal", "half_normal"}:
        return dist.HalfNormal(value.get("scale", 1.0))
    if family in {"student_t", "studentt", "t"}:
        return dist.StudentT(value.get("df", 5.0), value.get("loc", 0.0), value.get("scale", 1.0))
    if family in {"uniform", "flat"}:
        return dist.Uniform(value.get("low", 0.0), value.get("high", 1.0))
    if family in {"exponential", "exp"}:
        return dist.Exponential(1.0 / value.get("scale", 1.0))
    raise TypeError(f"Unsupported serialized prior distribution: {family!r}")


def _prior_to_mapping(value: Any) -> dist.Distribution:
    """Return the canonical in-memory NumPyro distribution.

    Parameters
    ----------
    value : object
        Public prior field value. Must be a supported
        ``numpyro.distributions`` object.
    """
    if isinstance(value, dist.Distribution):
        return value
    if isinstance(value, Mapping):
        return _mapping_to_numpyro_distribution(value)
    raise TypeError("Prior fields must be supported numpyro.distributions objects.")


@dataclass
class RedshiftPriorConfig:
    """Optional redshift-prior configuration."""
    z_grid: Sequence[float] | None = None
    pdf: Sequence[float] | None = None

    @property
    def enabled(self) -> bool:
        """Return True when a tabulated redshift prior is configured."""
        return self.z_grid is not None or self.pdf is not None

    def validate(self) -> None:
        """Validate the tabulated redshift PDF shape, ordering, and normalization."""
        if not self.enabled:
            return
        if self.z_grid is None or self.pdf is None:
            raise ValueError("redshift prior requires both z_grid and pdf.")
        z_grid = np.asarray(self.z_grid, dtype=float)
        pdf = np.asarray(self.pdf, dtype=float)
        if z_grid.ndim != 1 or pdf.ndim != 1 or z_grid.size != pdf.size or z_grid.size < 2:
            raise ValueError("redshift prior z_grid and pdf must be one-dimensional arrays of the same length >= 2.")
        if not np.all(np.isfinite(z_grid)) or not np.all(np.isfinite(pdf)):
            raise ValueError("redshift prior z_grid and pdf must be finite.")
        if np.any(np.diff(z_grid) <= 0.0):
            raise ValueError("redshift prior z_grid must be strictly increasing.")
        if z_grid[0] <= 0.0:
            raise ValueError("redshift prior z_grid must be strictly positive.")
        if np.any(pdf < 0.0):
            raise ValueError("redshift prior pdf must be non-negative.")
        norm = float(np.trapezoid(pdf, z_grid))
        if not np.isfinite(norm) or norm <= 0.0:
            raise ValueError("redshift prior must integrate to a positive finite value.")

    def to_mapping(self) -> dict[str, Any]:
        """Convert the redshift prior into the low-level model mapping."""
        if not self.enabled:
            return {}
        return {"redshift_pdf": {"z_grid": self.z_grid, "pdf": self.pdf}}


@dataclass
class HostPriorConfig:
    """Host-galaxy prior options."""
    gal_lgmet: Any | None = None
    gal_lgmet_scatter: Any | None = None
    gal_v_kms: Any | None = None
    gal_sigma_kms: Any | None = None
    dust_alpha: Any | None = None
    dust_umin: Any | None = None
    ebv_gal: Any | None = None
    log_ebv_gal: Any | None = None
    dust_delta: Any | None = None
    log_sfh_tau_gyr: Any | None = None
    log_sfh_age_gyr: Any | None = None
    log_sfh_tau_over_age: Any | None = None
    log_sfh_ssfr: Any | None = None
    log_sfh_burst_fraction: Any | None = None
    log_sfh_burst_age_gyr: Any | None = None
    log_sfh_burst_tau_gyr: Any | None = None
    u_lgmcrit: Any | None = None
    u_lgy_at_mcrit: Any | None = None
    u_indx_lo: Any | None = None
    u_indx_hi: Any | None = None
    u_tau_dep: Any | None = None

    def to_mapping(self) -> dict[str, Any]:
        """Convert host prior settings into model-site keys."""
        return _section_to_mapping(self)


@dataclass
class AGNPriorConfig:
    """AGN prior options."""
    log_amp: Any | None = None
    pl_slope: Any | None = None
    uv_slope: Any | None = None
    pl_bend_loc: Any | None = None
    log_pl_bend_loc: Any | None = None
    pl_bend_width: Any | None = None
    log_pl_bend_width: Any | None = None
    pl_cutoff: Any | None = None
    log_pl_cutoff: Any | None = None
    fcov: Any | None = None
    log_fcov: Any | None = None
    si: Any | None = None
    cool_lam: Any | None = None
    log_cool_lam: Any | None = None
    cool_width: Any | None = None
    log_cool_width: Any | None = None
    hot_lam: Any | None = None
    log_hot_lam: Any | None = None
    hot_width: Any | None = None
    log_hot_width: Any | None = None
    hot_fcov: Any | None = None
    log_hot_fcov: Any | None = None
    ebv_agn: Any | None = None
    log_ebv_agn: Any | None = None
    broad_lines_strength: Any | None = None
    log_broad_lines_strength: Any | None = None
    narrow_lines_strength: Any | None = None
    log_narrow_lines_strength: Any | None = None
    broad_line_width_kms: Any | None = None
    log_broad_line_width_kms: Any | None = None
    narrow_line_width_kms: Any | None = None
    log_narrow_line_width_kms: Any | None = None
    balmer_norm: Any | None = None
    log_balmer_norm: Any | None = None
    balmer_tau: Any | None = None
    log_balmer_tau: Any | None = None
    balmer_vel: Any | None = None
    log_balmer_vel: Any | None = None
    feii_norm: Any | None = None
    log_feii_norm: Any | None = None
    feii_fwhm: Any | None = None
    log_feii_fwhm: Any | None = None
    feii_shift: Any | None = None
    log_feii_op_over_uv: Any | None = None

    def to_mapping(self) -> dict[str, Any]:
        """Convert AGN prior settings into model-site keys."""
        return _section_to_mapping(
            self,
            {
                "log_amp": "log_agn_amp",
            },
        )


@dataclass
class NebularPriorConfig:
    """Nebular-emission prior options.

    ``f_dust`` controls the smooth fraction of non-escaping ionizing photons
    absorbed by dust, so the physical dust fraction is
    ``(1 - f_esc) * f_dust`` and always satisfies ``f_esc + f_dust_physical <= 1``.
    """
    logU: Any | None = None
    zgas: Any | None = None
    ne: Any | None = None
    f_esc: Any | None = None
    f_dust: Any | None = None
    lines_width: Any | None = None
    log_line_scale: Any | None = None

    def to_mapping(self) -> dict[str, Any]:
        """Convert nebular prior settings into model-site keys."""
        return _section_to_mapping(
            self,
            {
                "logU": "nebular_logU",
                "zgas": "nebular_zgas",
                "ne": "nebular_ne",
                "f_esc": "nebular_f_esc",
                "f_dust": "nebular_f_dust_fraction",
                "lines_width": "nebular_lines_width",
                "log_line_scale": "log_nebular_line_scale",
            },
        )


@dataclass
class LikelihoodPriorConfig:
    """Likelihood and calibration prior options.

    ``host_capture_slope`` and ``log_host_capture_slope`` are retained only so
    older configuration files still load; the capture-law slope is now fixed
    to two and these settings are ignored.
    """
    systematics_width: Any | None = None
    log_systematics_width: Any | None = None
    agn_systematics_width: Any | None = None
    log_agn_systematics_width: Any | None = None
    host_capture_scale_arcsec: Any | None = None
    log_host_capture_scale_arcsec: Any | None = None
    host_capture_slope: Any | None = None
    log_host_capture_slope: Any | None = None
    spectrum_scale: Any | None = None
    log_spectrum_scale: Any | None = None
    agn_variability_index: Any | None = None

    def to_mapping(self) -> dict[str, Any]:
        """Convert likelihood prior settings into model-site keys."""
        return _section_to_mapping(self)


def _section_to_mapping(section: Any, renames: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Convert non-None section fields into model prior mappings.

    Parameters
    ----------
    section : Any
        Prior section dataclass (e.g. ``HostPriorConfig``) whose fields hold distributions or None.
    renames : Mapping[str, str], optional
        Model prior key for fields whose site name differs from the field name; every other
        field maps to the site of the same name.
    """
    renames = renames or {}
    out: dict[str, Any] = {}
    for spec in fields(section):
        value = getattr(section, spec.name)
        if value is not None:
            out[renames.get(spec.name, spec.name)] = _prior_to_mapping(value)
    return out


@dataclass
class PriorConfig:
    """Object-oriented prior configuration for a jaxsedfit model.

    Parameters
    ----------
    redshift : RedshiftPriorConfig or mapping, optional
        Optional tabulated redshift prior used when
        ``Observation.redshift_mode='fit'``.
    stellar_mass : numpyro.distributions.Distribution, optional
        Prior for ``log_stellar_mass``.
    host : HostPriorConfig or mapping, optional
        Host-galaxy priors for dust, metallicity, SFH, and stellar kinematics.
    agn : AGNPriorConfig or mapping, optional
        AGN continuum, torus, line-strength, Balmer continuum, and Fe II priors.
    nebular : NebularPriorConfig or mapping, optional
        Nebular gas, escape/dust fraction, line-width, and line-scale priors.
    likelihood : LikelihoodPriorConfig or mapping, optional
        Priors for nuisance likelihood terms such as photometric systematics,
        host capture, and spectrum scale.
    """
    redshift: RedshiftPriorConfig = field(default_factory=RedshiftPriorConfig)
    stellar_mass: Any | None = None
    host: HostPriorConfig = field(default_factory=HostPriorConfig)
    agn: AGNPriorConfig = field(default_factory=AGNPriorConfig)
    nebular: NebularPriorConfig = field(default_factory=NebularPriorConfig)
    likelihood: LikelihoodPriorConfig = field(default_factory=LikelihoodPriorConfig)

    def __post_init__(self) -> None:
        """Normalize nested prior sections passed as mappings."""
        self.redshift = _coerce_dataclass(RedshiftPriorConfig, self.redshift)
        self.host = _coerce_dataclass(HostPriorConfig, self.host)
        self.agn = _coerce_dataclass(AGNPriorConfig, self.agn)
        self.nebular = _coerce_dataclass(NebularPriorConfig, self.nebular)
        self.likelihood = _coerce_dataclass(LikelihoodPriorConfig, self.likelihood)

    def validate(self) -> None:
        """Validate nested semantic prior objects."""
        self.redshift.validate()
        if self.host.log_sfh_tau_gyr is not None and self.host.log_sfh_tau_over_age is not None:
            raise ValueError("Configure only one of host.log_sfh_tau_gyr and host.log_sfh_tau_over_age.")

    def to_mapping(self) -> dict[str, Any]:
        """Return flat model-site keys with distributions kept as objects."""
        out: dict[str, Any] = {}
        if self.stellar_mass is not None:
            out["log_stellar_mass"] = _prior_to_mapping(self.stellar_mass)
        out.update(self.redshift.to_mapping())
        out.update(self.host.to_mapping())
        out.update(self.agn.to_mapping())
        out.update(self.nebular.to_mapping())
        out.update(self.likelihood.to_mapping())
        return out


@dataclass
class FitConfig:
    """Top-level configuration bundle for a single jaxsedfit fit.

    Parameters
    ----------
    observation : Observation or mapping
        Source metadata including redshift, object identifier, sky coordinates,
        and redshift-fitting mode.
    photometry : PhotometryData or mapping or None, optional
        Optional broadband measurements. At least one of photometry or
        spectroscopy must be supplied.
    filters : FilterSet or mapping, optional
        Explicit filter curves used for synthetic photometry. If omitted,
        filters are loaded from known filter names.
    galaxy : GalaxyConfig or mapping, optional
        Host-galaxy model, SSP grid, dust, cosmology, and wavelength-grid
        settings.
    nebular : NebularConfig or mapping, optional
        Host nebular-emission switches and fixed gas defaults.
    agn : AGNConfig or mapping, optional
        AGN continuum, torus, Fe II, Balmer continuum, and native line settings.
    likelihood : LikelihoodConfig or mapping, optional
        Photometric likelihood family, systematics, variability, local line
        projection, and aperture-capture options.
    spectroscopy : SpectroscopyData, sequence of SpectroscopyData, mapping, or None, optional
        Optional observed spectra for joint SED+spectrum fitting.
    inference : InferenceConfig or mapping, optional
        MAP, NUTS, and nested-sampling controls.
    output : OutputConfig or mapping, optional
        Plotting and persistence behavior.
    prior_config : PriorConfig or mapping, optional
        Priors consumed by the NumPyro model.
    """
    observation: Observation
    photometry: PhotometryData | None = None
    filters: FilterSet = field(default_factory=FilterSet)
    galaxy: GalaxyConfig = field(default_factory=GalaxyConfig)
    nebular: NebularConfig = field(default_factory=NebularConfig)
    agn: AGNConfig = field(default_factory=AGNConfig)
    likelihood: LikelihoodConfig = field(default_factory=LikelihoodConfig)
    spectroscopy: SpectroscopyData | Sequence[SpectroscopyData] | None = None
    spectrum: SpectrumConfig | None = None
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    prior_config: PriorConfig = field(default_factory=PriorConfig)

    def __post_init__(self) -> None:
        """Coerce mapping-style prior configs into :class:`PriorConfig`."""
        if self.photometry is not None:
            self.photometry = _coerce_dataclass(PhotometryData, self.photometry)
        self.prior_config = _coerce_prior_config(self.prior_config)
        if self.spectrum is not None:
            self.spectrum = _coerce_dataclass(SpectrumConfig, self.spectrum)
            shared = self.spectrum
            if shared.power_law_enabled is not None:
                self.agn.use_powerlaw_disk = bool(shared.power_law_enabled)
            if shared.host_enabled is not None:
                self.galaxy.fit_host = bool(shared.host_enabled)
            if shared.lines_enabled is not None:
                self.agn.fit_lines = bool(shared.lines_enabled)
            if shared.tied_lines is not None:
                self.agn.tied_lines = bool(shared.tied_lines)
            if shared.feii_enabled is not None:
                self.agn.fit_feii = bool(shared.feii_enabled)
            if shared.balmer_continuum_enabled is not None:
                self.agn.fit_balmer_continuum = bool(
                    shared.balmer_continuum_enabled
                )
            if shared.polynomial_tilt_enabled is not None:
                self.agn.fit_spectrum_tilt = bool(shared.polynomial_tilt_enabled)
            if shared.broadening_convolution is not None:
                self.agn.broadening_convolution = shared.broadening_convolution
            if shared.line_definitions is not None:
                self.agn.line_table = shared.line_definitions
            if shared.components:
                self.agn.components = shared.components

    def validate(self) -> None:
        """Validate nested config components that require runtime checks."""
        # Re-apply a shared spectrum config in case it was assigned or edited
        # after FitConfig construction.
        if self.spectrum is not None:
            self.__post_init__()
        self.observation.validate()
        if self.photometry is not None:
            self.photometry.validate()
        self.galaxy.validate()
        self.nebular.validate()
        self.agn.validate()
        for spectrum in self.spectroscopy_list:
            spectrum.validate()
        if self.photometry is None and not self.spectroscopy_list:
            raise ValueError("Provide photometry, spectroscopy, or both.")
        if not self.galaxy.fit_host and not self.agn.fit_agn:
            raise ValueError("At least one of galaxy.fit_host or agn.fit_agn must be True.")
        self.prior_config.validate()
        if (
            self.galaxy.tie_stellar_nebular_metallicity
            and self.prior_config.host.gal_lgmet is not None
            and self.prior_config.nebular.zgas is not None
        ):
            raise ValueError(
                "When galaxy.tie_stellar_nebular_metallicity=True, configure only one of "
                "prior_config.host.gal_lgmet and prior_config.nebular.zgas as the shared metallicity prior."
            )

    def to_dict(self) -> dict[str, Any]:
        """Convert the dataclass tree into a plain Python dictionary."""
        return serialize_config(self)

    @property
    def spectroscopy_list(self) -> list[SpectroscopyData]:
        """Return spectroscopy payloads as a list while preserving legacy single-spectrum input."""
        if self.spectroscopy is None:
            return []
        if isinstance(self.spectroscopy, SpectroscopyData):
            return [self.spectroscopy]
        return list(self.spectroscopy)


def _coerce_dataclass(cls, value: Any):
    """Convert a mapping or existing instance into the requested dataclass.

    Parameters
    ----------
    cls : type
        Dataclass type to construct.
    value : object
        Existing instance or mapping of dataclass field names to values.
    """
    if isinstance(value, cls):
        return value
    if isinstance(value, Mapping):
        data = dict(value)
        if cls is Observation and "fit_redshift" in data and "redshift_mode" not in data:
            data["redshift_mode"] = "fit" if bool(data.pop("fit_redshift")) else "fixed"
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            unknown_list = ", ".join(sorted(unknown))
            raise TypeError(f"Unknown {cls.__name__} field(s): {unknown_list}")
        kwargs = {}
        for field_name, field_def in cls.__dataclass_fields__.items():
            if field_name not in data:
                continue
            kwargs[field_name] = data[field_name]
        return cls(**kwargs)
    raise TypeError(f"Cannot coerce {type(value)!r} to {cls.__name__}")


def _coerce_prior_config(value: Any) -> PriorConfig:
    """Coerce structured prior mappings into :class:`PriorConfig`.

    Parameters
    ----------
    value : object
        Existing :class:`PriorConfig`, mapping, or ``None``.
    """
    if isinstance(value, PriorConfig):
        return value
    if value is None:
        return PriorConfig()
    if not isinstance(value, Mapping):
        return _coerce_dataclass(PriorConfig, value)

    data = dict(value)
    nested_keys = {"redshift", "stellar_mass", "host", "agn", "nebular", "likelihood"}
    unknown = set(data) - nested_keys
    if unknown:
        unknown_list = ", ".join(sorted(unknown))
        raise TypeError(f"Unknown PriorConfig section(s): {unknown_list}")
    if data and not any(key in data for key in nested_keys):
        raise ValueError("prior_config mappings must use structured PriorConfig sections.")
    return PriorConfig(
        redshift=_coerce_dataclass(RedshiftPriorConfig, data.get("redshift", {})),
        stellar_mass=data.get("stellar_mass"),
        host=_coerce_dataclass(HostPriorConfig, data.get("host", {})),
        agn=_coerce_dataclass(AGNPriorConfig, data.get("agn", {})),
        nebular=_coerce_dataclass(NebularPriorConfig, data.get("nebular", {})),
        likelihood=_coerce_dataclass(LikelihoodPriorConfig, data.get("likelihood", {})),
    )


def fit_config_from_mapping(data: Mapping[str, Any]) -> FitConfig:
    """Build a validated FitConfig from a nested mapping.

    Parameters
    ----------
    data : Mapping[str, Any]
        Nested mapping of ``FitConfig`` fields (e.g. parsed from JSON).
    """
    valid_top_level = set(FitConfig.__dataclass_fields__)
    unknown = set(data) - valid_top_level
    if unknown:
        unknown_list = ", ".join(sorted(unknown))
        raise TypeError(f"Unknown FitConfig field(s): {unknown_list}")

    filters_raw = data.get("filters", {})
    if isinstance(filters_raw, Mapping):
        curves_raw = filters_raw.get("curves", [])
        filters_obj = FilterSet(
            curves=[_coerce_dataclass(FilterCurve, curve) if isinstance(curve, Mapping) else curve for curve in curves_raw],
        )
    else:
        filters_obj = _coerce_dataclass(FilterSet, filters_raw)

    agn_obj = _coerce_dataclass(AGNConfig, data.get("agn", {}))

    spectroscopy_raw = data.get("spectroscopy")
    if spectroscopy_raw is None:
        spectroscopy_obj = None
    elif isinstance(spectroscopy_raw, SequenceABC) and not isinstance(spectroscopy_raw, (str, bytes, bytearray, Mapping, SpectroscopyData)):
        spectroscopy_obj = [
            _coerce_dataclass(SpectroscopyData, item)
            for item in spectroscopy_raw
        ]
    else:
        spectroscopy_obj = _coerce_dataclass(SpectroscopyData, spectroscopy_raw)

    cfg = FitConfig(
        observation=_coerce_dataclass(Observation, data["observation"]),
        photometry=(
            None
            if data.get("photometry") is None
            else _coerce_dataclass(PhotometryData, data["photometry"])
        ),
        filters=filters_obj,
        galaxy=_coerce_dataclass(GalaxyConfig, data.get("galaxy", {})),
        nebular=_coerce_dataclass(NebularConfig, data.get("nebular", {})),
        agn=agn_obj,
        likelihood=_coerce_dataclass(LikelihoodConfig, data.get("likelihood", {})),
        spectroscopy=spectroscopy_obj,
        spectrum=(
            None
            if data.get("spectrum") is None
            else _coerce_dataclass(SpectrumConfig, data["spectrum"])
        ),
        inference=_coerce_dataclass(InferenceConfig, data.get("inference", {})),
        output=_coerce_dataclass(OutputConfig, data.get("output", {})),
        prior_config=_coerce_prior_config(data.get("prior_config", {})),
    )
    cfg.validate()
    return cfg


def serialize_config(value: Any) -> Any:
    """Convert config-like objects into JSON-serializable Python values.


    Parameters
    ----------
    value : object
        Dataclass, mapping, sequence, NumPy array, NumPyro distribution, or
        scalar value to convert into JSON-compatible containers.
    """
    prior = _numpyro_distribution_to_mapping(value)
    if prior is not None:
        return serialize_config(prior)
    if hasattr(value, "to_state") and value.__class__.__module__.endswith(
        "spectral_custom_components"
    ):
        return serialize_config(value.to_state())
    if is_dataclass(value):
        return {
            item.name: serialize_config(getattr(value, item.name))
            for item in fields(value)
        }
    if isinstance(value, dict):
        return {k: serialize_config(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serialize_config(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value
