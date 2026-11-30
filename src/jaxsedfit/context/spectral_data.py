"""Spectral pixel coverage, line coverage and aperture capture tables."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..config import FitConfig

C_KMS = 299792.458


# ln host capture scale (arcsec) grid of ``ModelContext.spec_host_capture_table``.
SPEC_CAPTURE_LOG_R_GRID = np.linspace(np.log(1.0e-3), np.log(1.0e3), 241)


def _seeing_aperture_capture(host_scale_arcsec, aperture_radius_arcsec, psf_fwhm_arcsec, n_quad=256):
    """Fraction of the host light inside a circular aperture after Gaussian seeing.

    The host has the profile of the capture law, Sigma ~ (1 + (r/R)^2)^-2, whose
    enclosed fraction is r^2 / (r^2 + R^2). A point at radius r blurred by a
    Gaussian of width sigma lands inside radius a with probability
    ncx2.cdf(a^2/sigma^2, 2, r^2/sigma^2), and this is integrated over the
    profile with Gauss-Legendre quadrature in u = r^2 / (r^2 + R^2).

    Parameters
    ----------
    host_scale_arcsec : array_like
        Host capture scales R (arcsec).
    aperture_radius_arcsec, psf_fwhm_arcsec : float
        Aperture radius and seeing FWHM (arcsec).
    """
    from scipy.stats import ncx2

    sigma = float(psf_fwhm_arcsec) / 2.354820045
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    u = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    host = np.asarray(host_scale_arcsec, dtype=float)[:, None]
    r2 = host**2 * u / (1.0 - u)
    p_in = ncx2.cdf((float(aperture_radius_arcsec) / sigma) ** 2, 2, r2 / sigma**2)
    return np.sum(w * p_in, axis=1)


def spectral_aperture_capture_tables(aperture_diameter_arcsec, psf_fwhm_arcsec, flux_calibration):
    """Host capture tables and AGN capture fractions of each spectrum.

    Parameters
    ----------
    aperture_diameter_arcsec, psf_fwhm_arcsec : array_like
        Per-spectrum aperture diameter and seeing FWHM (arcsec, NaN if unknown).
    flux_calibration : sequence of str
        Per-spectrum ``SpectroscopyData.flux_calibration``.

    Returns
    -------
    host_table : numpy.ndarray
        Host capture fraction on ``SPEC_CAPTURE_LOG_R_GRID``, shape
        (n_spectra, n_grid). With both the aperture and the seeing, the exact
        seeing-blurred capture, divided by the point-source capture for
        point-source calibrated spectra. With only one, the capture law with that
        radius (the aperture radius, or sqrt(2) sigma of the PSF). With neither, 1.
    agn_capture : numpy.ndarray
        Point-source capture fraction, below 1 only for ``"aperture"`` calibrated
        spectra with both the aperture and the seeing.
    """
    aperture = np.asarray(aperture_diameter_arcsec, dtype=float)
    fwhm = np.asarray(psf_fwhm_arcsec, dtype=float)
    host_scale = np.exp(SPEC_CAPTURE_LOG_R_GRID)
    host_table = np.ones((aperture.size, host_scale.size), dtype=float)
    agn_capture = np.ones(aperture.size, dtype=float)
    for i in range(aperture.size):
        has_aperture = bool(np.isfinite(aperture[i]) and aperture[i] > 0.0)
        has_psf = bool(np.isfinite(fwhm[i]) and fwhm[i] > 0.0)
        if has_aperture and has_psf:
            radius = 0.5 * aperture[i]
            sigma = fwhm[i] / 2.354820045
            point = 1.0 - np.exp(-(radius**2) / (2.0 * sigma**2))
            host = _seeing_aperture_capture(host_scale, radius, fwhm[i])
            if str(flux_calibration[i]).lower() == "aperture":
                host_table[i] = host
                agn_capture[i] = point
            else:
                host_table[i] = np.clip(host / point, 0.0, 1.0)
        elif has_aperture or has_psf:
            radius = 0.5 * aperture[i] if has_aperture else np.sqrt(2.0) * fwhm[i] / 2.354820045
            host_table[i] = radius**2 / (radius**2 + host_scale**2)
    return host_table, agn_capture


# Nominal line widths (FWHM, km/s) of the broad and narrow families that decide
# whether a line is covered by the spectrum (model.DEFAULT_*_LINE_WIDTH_KMS).
LINE_COVERAGE_FWHM_KMS = (3000.0, 500.0)
# Points of the per-object coverage table in observed log wavelength.
LINE_COVERAGE_GRID_SIZE = 8192
# A pixel spacing more than this many times the spacing on the other side is a gap.
GAP_SPACING_RATIO = 1.5


def spectral_pixel_intervals(wave, mask, spectrum_index, padding=None):
    """Observed-frame wavelength interval [lo, hi] of every valid spectral pixel.

    Each pixel extends half-way to its neighbours in the same spectrum, so
    neighbouring pixels tile the range without holes. It does not extend past
    the first or last pixel of a spectrum, nor into a gap in the wavelength grid
    (a spacing more than ``GAP_SPACING_RATIO`` times the spacing on the other
    side, e.g. a detector gap or pixels removed from the data). Masked, padded
    and non-finite pixels get an empty interval.

    Parameters
    ----------
    wave : array_like
        Observed wavelengths in Angstrom, shape (n_pixels,).
    mask : array_like
        True for valid pixels.
    spectrum_index : array_like
        Spectrum of each pixel.
    padding : array_like, optional
        True for padding pixels.

    Returns
    -------
    lo, hi : numpy.ndarray
        Interval edges in Angstrom.
    """
    wave = np.asarray(wave, dtype=float)
    index = np.asarray(spectrum_index)
    valid = np.asarray(mask, dtype=bool) & np.isfinite(wave) & (wave > 0.0)
    if padding is not None and np.size(padding) == wave.size:
        valid &= ~np.asarray(padding, dtype=bool)
    n = wave.size
    gap_left = np.full(n, np.inf)
    gap_right = np.full(n, np.inf)
    if n > 1:
        d = np.diff(wave)
        same = (index[1:] == index[:-1]) & (d > 0.0)
        gap_left[1:] = np.where(same, d, np.inf)
        gap_right[:-1] = np.where(same, d, np.inf)
    with np.errstate(invalid="ignore"):
        extend_left = np.isfinite(gap_left) & (~np.isfinite(gap_right) | (gap_left <= GAP_SPACING_RATIO * gap_right))
        extend_right = np.isfinite(gap_right) & (~np.isfinite(gap_left) | (gap_right <= GAP_SPACING_RATIO * gap_left))
    # Neither spectrum ends nor pixels next to a gap extend outward; an end
    # pixel has no finite spacing on its outer side, so extend_* is False there.
    left = np.where(extend_left, 0.5 * np.where(np.isfinite(gap_left), gap_left, 0.0), 0.0)
    right = np.where(extend_right, 0.5 * np.where(np.isfinite(gap_right), gap_right, 0.0), 0.0)
    left = np.where(valid, left, 0.0)
    right = np.where(valid, right, 0.0)
    return wave - left, wave + right


def spectral_line_coverage_table(wave, mask, spectrum_index, padding=None, n_spectra=1):
    """Fraction of a broad and of a narrow line profile that falls on valid pixels.

    The fraction depends only on the observed wavelength (the profile widths are
    fixed velocities), so it is tabulated once per object on a log-wavelength
    grid and interpolated in the model. With several spectra the largest
    fraction among them counts (repeated spectra of one range are not added).

    Returns
    -------
    grid : numpy.ndarray
        ``(log_start, log_step)`` of the grid in ln(Angstrom).
    fraction : numpy.ndarray
        Shape (2, LINE_COVERAGE_GRID_SIZE): broad, then narrow.
    """
    from scipy.special import ndtr

    wave = np.asarray(wave, dtype=float)
    index = np.asarray(spectrum_index)
    lo, hi = spectral_pixel_intervals(wave, mask, index, padding)
    occupied = hi > lo
    fraction = np.zeros((2, LINE_COVERAGE_GRID_SIZE))
    if not np.any(occupied):
        return np.array([0.0, 1.0]), fraction
    pad = 8.0 * max(LINE_COVERAGE_FWHM_KMS) / 299792.458
    log_lo = float(np.log(lo[occupied].min())) - pad
    log_hi = float(np.log(hi[occupied].max())) + pad
    step = (log_hi - log_lo) / (LINE_COVERAGE_GRID_SIZE - 1)
    centre = np.exp(log_lo + step * np.arange(LINE_COVERAGE_GRID_SIZE))
    for k in range(max(int(n_spectra), 1)):
        sel = occupied & (index == k)
        if not np.any(sel):
            continue
        # Merge touching pixel intervals into runs: the profile integral over a
        # run is the difference of two normal CDFs.
        order = np.argsort(lo[sel])
        run_lo, run_hi = lo[sel][order], hi[sel][order]
        starts = np.r_[True, run_lo[1:] > run_hi[:-1] * (1.0 + 1.0e-12)]
        runs_lo = run_lo[starts]
        runs_hi = np.maximum.reduceat(run_hi, np.flatnonzero(starts))
        for f, fwhm in enumerate(LINE_COVERAGE_FWHM_KMS):
            sigma = centre * (fwhm / 299792.458) / 2.354820045
            frac = (ndtr((runs_hi[None, :] - centre[:, None]) / sigma[:, None])
                    - ndtr((runs_lo[None, :] - centre[:, None]) / sigma[:, None])).sum(axis=1)
            fraction[f] = np.maximum(fraction[f], np.clip(frac, 0.0, 1.0))
    return np.array([log_lo, step]), fraction


def _build_spectral_prior_config(cfg: FitConfig, spec_fluxes: np.ndarray, spec_mask: np.ndarray) -> Mapping[str, Any] | None:
    """Build standard data-scale priors for joint spectral fitting.

    Parameters
    ----------
    cfg : FitConfig
        Fit configuration; uses ``cfg.agn`` smart-prior options and ``cfg.observation.redshift``.
    spec_fluxes : numpy.ndarray
        Concatenated observed spectral fluxes in mJy, shape (n_pix,).
    spec_mask : numpy.ndarray
        Boolean mask of usable spectral pixels, shape (n_pix,).
    """
    spectral_cfg = cfg.agn
    if not bool(spectral_cfg.use_smart_line_priors):
        return None
    from ..spectral.api import build_spectral_prior_config

    flux = np.asarray(spec_fluxes, dtype=float)
    mask = np.asarray(spec_mask, dtype=bool)
    valid = mask & np.isfinite(flux)
    flux_for_priors = flux[valid]
    if flux_for_priors.size == 0:
        flux_for_priors = np.asarray([max(float(spectral_cfg.line_flux_scale_mjy), 1.0e-8)], dtype=float)
    flux_rest = flux_for_priors * (1.0 + float(cfg.observation.redshift))
    prior_config = build_spectral_prior_config(
        flux_rest,
        include_elg_narrow_lines=bool(spectral_cfg.include_elg_narrow_lines),
        include_high_ionization_lines=bool(spectral_cfg.include_high_ionization_lines),
    )
    if hasattr(prior_config, "to_mapping"):
        prior_config = prior_config.to_mapping()
    else:
        prior_config = dict(prior_config)
    # Use stable NUTS geometry: amplitudes and active width
    # coordinates live on standardized prior coordinates before block-dense
    # mass adaptation.
    prior_config["standardize_active_priors"] = True
    return prior_config


def _fix_line_table_amplitudes(cfg: FitConfig, prior_config: Mapping[str, Any]):
    """Move data-scaled amplitude bounds out of a fixed tied-line table.

    With ``agn.line_activation_rest`` the line table is shared by objects of
    different flux levels (:func:`jaxsedfit.fit_batch`), so its structure must not
    depend on the data. The data-scaled ``inisca``/``minsca``/``maxsca`` of each row
    become per-group arrays for the context, and the table keeps placeholders.

    Returns
    -------
    prior_config : dict
        Copy of ``prior_config`` with placeholder amplitudes in the line table.
    amp_groups : numpy.ndarray
        (init, min, max) amplitude of each tied-line flux group, shape (3, n_groups).
    """
    from ..spectral.api import SpectralComponentConfig, build_joint_tied_line_meta

    agn = cfg.agn
    table = (prior_config.get("line") or {}).get("table")
    if not (agn.fit_lines and agn.tied_lines and agn.line_table is None and isinstance(table, list)):
        return prior_config, np.zeros((3, 0))
    meta = build_joint_tied_line_meta(
        SpectralComponentConfig(
            line_prior_config=prior_config,
            line_coverage_rest=tuple(agn.line_activation_rest),
            include_elg_narrow_lines=bool(agn.include_elg_narrow_lines),
            include_high_ionization_lines=bool(agn.include_high_ionization_lines),
        )
    )
    if meta is None:
        return prior_config, np.zeros((3, 0))
    amp_groups = np.stack([np.asarray(meta[k], dtype=float) for k in ("amp_init_group", "amp_min_group", "amp_max_group")])
    prior_config = dict(prior_config)
    prior_config["line"] = {
        **prior_config["line"],
        "table": [{**row, "inisca": 0.01, "minsca": 1.0e-4, "maxsca": 1.0} for row in table],
    }
    return prior_config, amp_groups


def usable_spectral_pixels(spectrum) -> np.ndarray:
    """Boolean mask of a spectrum's pixels that enter the likelihood.

    Parameters
    ----------
    spectrum : SpectroscopyData
        One spectrum; its own ``mask`` is combined with finite, positive
        wavelengths and errors and finite fluxes.
    """
    wave = np.asarray(spectrum.wave_obs, dtype=float)
    flux = np.asarray(spectrum.fluxes, dtype=float)
    err = np.asarray(spectrum.errors, dtype=float)
    mask = np.asarray(spectrum.mask if spectrum.mask is not None else np.ones_like(wave, dtype=bool), dtype=bool)
    return mask & np.isfinite(wave) & np.isfinite(flux) & np.isfinite(err) & (wave > 0.0) & (err > 0.0)


def spectral_coverage_rest(spec_wave, spec_mask, redshift: float, margin_kms: float) -> tuple[float, float] | None:
    """Rest-frame (min, max) wavelength covered by usable spectral pixels, widened by a margin.

    Parameters
    ----------
    spec_wave : array_like
        Observed-frame pixel wavelengths in Angstrom.
    spec_mask : array_like of bool
        Usable pixels.
    redshift : float
        Source redshift.
    margin_kms : float
        Velocity margin added on both sides.
    """
    spec_wave = np.asarray(spec_wave, dtype=float)
    valid = np.asarray(spec_mask, dtype=bool) & np.isfinite(spec_wave) & (spec_wave > 0.0)
    if not np.any(valid):
        return None
    redshift = max(float(redshift), 0.0)
    margin = max(float(margin_kms), 0.0) / C_KMS
    rest_min = float(np.min(spec_wave[valid]) / (1.0 + redshift))
    rest_max = float(np.max(spec_wave[valid]) / (1.0 + redshift))
    return (rest_min * (1.0 - margin), rest_max * (1.0 + margin))
