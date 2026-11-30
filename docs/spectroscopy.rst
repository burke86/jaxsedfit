Spectroscopy
============

Spectra are added with :class:`jaxsedfit.SpectroscopyData`; there is no separate
switch. A spectrum can be fitted together with photometry (a joint fit) or on its
own. The :doc:`tutorials` include a joint fit of a Chimera, whose true host and AGN
spectra are known, and of an SDSS quasar with BandWagon photometry.

Adding a spectrum
-----------------

Spectroscopic ``fluxes`` and ``errors`` are observed-frame flux densities in mJy on
the ``wave_obs`` grid (observed-frame vacuum wavelengths in Å):

.. code-block:: python

   from jaxsedfit import SpectroscopyData

   cfg.spectroscopy = SpectroscopyData(
       wave_obs=wave,
       fluxes=flux_mjy,
       errors=err_mjy,
       mask=good,                     # optional: True keeps a pixel
       instrument="sdss",
       aperture_diameter_arcsec=3.0,  # fiber or slit size
       resolving_power=2000.0,
   )

``resolving_power`` sets the instrumental broadening of the model. Several spectra
can be passed as a list (see `Multiple spectra`_).

Enable the AGN emission lines, Fe II and Balmer continuum that the spectrum
resolves on the AGN configuration (see :doc:`agn`):

.. code-block:: python

   cfg.agn.fit_lines = True
   cfg.agn.fit_feii = True
   cfg.agn.fit_balmer_continuum = True
   cfg.agn.tied_lines = True

The spectral Fe II uses the jaxqsofit UV + optical Fe II template, the same
template as the SED-scale Fe II (see the Fe II template section of :doc:`agn`).
A K-component Fe II basis can replace it; the spectrum then fits the basis
weights (see the Fe II basis section of :doc:`agn`).

For the host, fit the stellar kinematics and use an SFH with a recent burst (see
:doc:`host`):

.. code-block:: python

   cfg.galaxy.fit_host_kinematics = True
   cfg.galaxy.host_sfh_model = "delayed_burst"

A spectrum constrains the host's absorption lines and continuum shape far more
tightly than photometry. Without the velocity dispersion and the burst, the host
model cannot follow a real galaxy spectrum, and the AGN continuum absorbs the
misfit: in tests on Chimeras (real galaxies with an added quasar of known
luminosity), the AGN luminosity came out too high and the stellar mass too low.

In joint fits the host's nebular emission (see :doc:`host`) is also drawn on the
spectrum: the CIGALE nebular lines, including the higher-order Balmer lines, and the
nebular continuum. Their strength follows the ionizing photons of the young stars,
as on the photometry, so the lines constrain the SFR; they move with the stellar
velocity and have the nebular ``lines_width`` (FWHM, 300 km/s by default) combined
with the instrumental resolution. The AGN narrow lines add only what the host lines
do not explain. Spectrum-only fits do not include the host nebular emission.

By default the nebular line ratios are fixed (``logU = -2``, ``zgas = 0.019``,
``ne = 100``). When the spectrum covers the strong host lines ([O II], Hβ,
[O III], Hα, [N II]), free the ionization parameter and the gas metallicity, and
the line width, so the ratios and widths can follow the data; otherwise lines the
fixed ratios cannot match go into the AGN narrow lines:

.. code-block:: python

   from numpyro import distributions as dist

   cfg.prior_config.nebular.logU = dist.TruncatedNormal(
       loc=-2.5, scale=1.0, low=-4.0, high=-1.0
   )
   cfg.prior_config.nebular.zgas = dist.TruncatedNormal(
       loc=0.02, scale=0.01, low=1.0e-4, high=0.05
   )
   cfg.prior_config.nebular.lines_width = dist.TruncatedNormal(
       loc=300.0, scale=150.0, low=50.0, high=1000.0
   )
   # Fit the gas metallicity separately from the stellar one (they are tied by default).
   cfg.galaxy.tie_stellar_nebular_metallicity = False

These priors must be ``Normal`` or ``TruncatedNormal`` (see :doc:`host`).

Spectrum calibration and apertures
----------------------------------

A fiber or slit spectrum sees only part of an extended host, and its flux
calibration can differ from the photometry's in both level and shape. Three terms
handle this; :doc:`likelihood` summarizes them with the other error-model terms.

**Gray scale.** Each spectrum gets a free scale factor :math:`s_{\rm spec}` that
multiplies its whole model, with prior
:math:`\log_{10} s_{\rm spec} \sim \mathcal{N}(0, \sigma)`, where
:math:`\sigma` is ``cfg.likelihood.spectrum_scale_prior_sigma_dex`` (0.1 dex by
default). It is fitted by default whenever the fit has photometry
(``fit_spectrum_scale=None``); a spectrum-only fit has nothing to scale against.
Set ``fit_spectrum_scale=False`` only when the spectrum is calibrated to the same
total flux as the photometry, as for simulated data. The outputs are
``log_spectrum_scale`` (natural log) and ``spectrum_scale_fit``.

**Aperture capture.** The spectrum captures a fraction :math:`\eta_{\rm spec}` of
the extended host (see :doc:`photometry`), set by its ``aperture_diameter_arcsec``
and ``psf_fwhm_arcsec`` (the seeing). With only one of the two, that one is the
capture radius. With both, :math:`\eta_{\rm spec}` is the exact fraction of the
host light inside the aperture after the seeing blur, which is 5-30% lower than the
aperture alone gives for hosts of 0.3-3 arcsec in 2-3 arcsec fibers. At each pixel
the model is

.. math::

   f^{\rm spec} = s_{\rm spec}
   \left[ \eta_{\rm pt} f^{\rm compact} + \eta_{\rm spec} f^{\rm extended} \right].

``SpectroscopyData.flux_calibration`` sets the point-source term. The default,
``"point_source"``, is the SDSS, BOSS and DESI convention: standard stars observed
through the same fibers correct the fiber loss of a point source, so
:math:`\eta_{\rm pt} = 1` and :math:`\eta_{\rm spec}` is the host capture divided
by the point-source capture. With ``"aperture"`` (flux inside the aperture, no loss
correction), :math:`\eta_{\rm pt} = 1 - \exp(-a^2 / 2\sigma^2)` for aperture radius
:math:`a` and seeing width :math:`\sigma`.

**Continuum tilt.** ``cfg.agn.fit_spectrum_tilt = True`` (off by default; also set
by ``SpectrumConfig(polynomial_tilt_enabled=True)``) multiplies the stellar and AGN
continuum of the spectra by a power law in wavelength,

.. math::

   \left( \lambda / \lambda_{\rm pivot} \right)^{\tau},
   \qquad \tau \sim \mathcal{N}(0, 0.1),

where :math:`\lambda_{\rm pivot}` is the median observed wavelength of the spectra.
It absorbs a smooth error in the spectrum's flux-calibration slope, such as from
differential slit losses, without changing the photometry. One tilt is shared by all
spectra; the emission lines, Fe II and the Balmer continuum are not tilted. The
output is ``spectral_continuum_tilt``. Leave it off unless the spectrum's shape is
known to be unreliable: it is partly degenerate with the dust attenuation and the
AGN continuum slope.

Lines at the edges of the spectrum, in gaps and in masks
--------------------------------------------------------

In a joint fit each emission line reaches the photometry exactly once: as the
fitted spectral Gaussians when the spectrum covers it, or as a fixed-ratio
template line scaled to the fitted lines when it does not. A line is covered
when at least half of its profile falls on valid spectral pixels. The profile
is a Gaussian at the nominal width of its family (3000 km/s FWHM for broad
lines, 500 km/s for narrow ones), so the decision does not depend on the fitted
widths. At the edge of a spectrum this is the same as asking whether the line
centre lies inside the data. Inside the spectrum it also accounts for masked
pixels and for gaps in the wavelength grid (detector gaps, or pixels removed
from the data): a line that falls in a masked region or a gap is taken from the
template, while a broad line with a few masked pixels at its peak but
well-sampled wings stays fitted. Broad and narrow parts are judged separately,
so a narrow core can be extrapolated while the broad line around it is fitted.
With several spectra, the spectrum that covers the most of the profile counts.

Each fitted component is matched to its nearest template line (0.5% tolerance)
and shares the decision of that line's part of the same family. Covered, the
fitted component enters the photometry (and the plotted SED) and that part of
the template line is not extrapolated; not covered, it is extrapolated and the
component is left out, even if its wing reaches the data (the tied-line table
activates a line as soon as its broad wings reach the spectrum, e.g. Ly-alpha
whenever the spectrum starts blueward of about rest 1294 Å). Fitted components
without a template counterpart use their own centre. Template lines inside the
data that the spectral model does not contain are not extrapolated. The
extrapolation anchors use only counted fitted components matched to a template
line of the same family, and the template denominators sum exactly those lines.
``agn.line_coverage_margin_kms`` does not enter this rule.

Approximations: the decision is all-or-nothing per line, so a covered line
enters the photometry with its full symmetric fitted profile (without IGM
absorption), and an uncovered one is taken from the template although part of
it may still constrain the spectral fit. With a fitted redshift the step is
smoothed, so a transition counts as ``w`` (fitted) plus ``1 - w`` (template). A
fitted component whose amplitude is exactly zero counts as absent. A fitted
line whose nearest template line is a different transition shares that line's
decision: fitted [N II] 6549.85 has no 6548 template line, so it follows
H-alpha; this only matters at z below about 0.4.

With the host-capture model the photometry contains only the host-captured
fraction of the native narrow SED lines; when the spectral model replaces the
native lines, exactly that captured amount is removed.

Multiple spectra
----------------

Pass a list to fit several spectra together, for example from different
instruments or epochs:

.. code-block:: python

   cfg.spectroscopy = [
       SpectroscopyData(wave_obs=w_sdss, fluxes=f_sdss, errors=e_sdss,
                        instrument="sdss", aperture_diameter_arcsec=3.0,
                        resolving_power=2000.0),
       SpectroscopyData(wave_obs=w_desi, fluxes=f_desi, errors=e_desi,
                        instrument="desi", aperture_diameter_arcsec=1.5,
                        resolving_power=4000.0),
   ]

Each spectrum gets its own line-spread function (from its ``resolving_power``), gray
scale factor :math:`s_{\rm spec}` and, with the capture model, host capture fraction
:math:`\eta_{\rm spec}` (from its aperture). Everything else is shared: one host and
one AGN, the spectral jitter ``frac_jitter`` and, when enabled, the continuum tilt.

By default the AGN is assumed to be the same in every spectrum, and the scale
factors absorb only a gray change. With ``fit_spectrum_agn_variability=True``, each
spectrum also gets a log amplitude :math:`\ln A_i` relative to the photometry. The
disk, broad lines, Fe II, Balmer continuum and torus respond to it with the same
wavelength index and responsivities as the photometric ``variability_uncertainty``
term (see :doc:`likelihood`). The host and the narrow lines do not change. In
injection tests on Chimera spectra, this term recovers only about half of an
injected :math:`\ln A`, because the gray scale absorbs the rest where the quasar
dominates.

``result.spectrum.observations[i]`` returns spectrum ``i``'s data, model and
residuals (see `Reading spectral results`_), and
``fitter.plot_spectrum(spectrum_index=i)`` plots it. Indices follow the order of
the list.

Faint AGN
---------

When the AGN contributes only a few percent of the optical light, a joint fit can
attribute part of any remaining host misfit to the AGN continuum, which sets a
floor on the inferred AGN luminosity. In tests with one massive Chimera host
(log M* = 11.25), the fitted AGN bolometric luminosity stayed near
10\ :sup:`44` erg s\ :sup:`-1` even when the true AGN was up to 100 times fainter.
Treat faint-AGN luminosities from joint fits as upper limits unless the broad
lines or the continuum shape clearly require the AGN.

Spectrum-only fits
------------------

Photometry is optional, so a spectrum can be fitted on its own:

.. code-block:: python

   from jaxsedfit import FitConfig, SpectroscopyData

   cfg = FitConfig(
       observation=observation,
       spectroscopy=SpectroscopyData(
           wave_obs=wave, fluxes=flux, errors=error, resolving_power=2000
       ),
   )

The ``jaxqsofit`` package provides a spectrum-focused interface to the same
spectral model.

Spectral components
-------------------

:class:`jaxsedfit.SpectrumConfig` switches the spectral components with the same
config object as standalone ``jaxqsofit``:

.. code-block:: python

   from jaxsedfit import SpectrumConfig

   cfg.spectrum = SpectrumConfig(
       power_law_enabled=True,
       host_enabled=True,
       lines_enabled=True,
       feii_enabled=True,
       balmer_continuum_enabled=True,
       line_definitions=line_table,
       components=[component],
   )

``line_definitions`` and ``components`` take the line table and custom components
described in :doc:`agn`. Photometry, preprocessing and inference settings stay in
their own sections of :class:`jaxsedfit.FitConfig`.

Reading spectral results
------------------------

``result.spectrum`` is the supported interface for spectral results. It has named,
unit-explicit fields, so user code does not depend on internal NumPyro site names.
Every numerical field keeps the posterior-draw axis.

The fitted model and its components have shape ``(draw, pixel)``:

.. code-block:: python

   spectrum = result.spectrum
   wave = spectrum.wavelength_obs_angstrom
   model_draws = spectrum.model_flux_mjy
   continuum_draws = spectrum.continuum_flux_mjy
   line_draws = spectrum.line_flux_density_mjy
   feii_draws = spectrum.feii_flux_density_mjy
   balmer_draws = spectrum.balmer_flux_density_mjy

Each Gaussian component of a line has its own name:

.. code-block:: python

   hb1 = result.spectrum.lines["Hb_br_1"]
   hb1.amplitude_mjy, hb1.fwhm_kms, hb1.flux_w_m2

The available quantities are ``amplitude_mjy``, ``center_rest_angstrom``,
``sigma_ln_lambda``, ``fwhm_kms``, ``velocity_offset_kms`` and ``flux_w_m2``. The
amplitude and integrated flux describe the source model before per-spectrum
calibration or aperture scaling. The metadata fields are ``parent_line``,
``component_index``, ``kind`` and ``rest_wavelength_angstrom``. Single-component
lines have no ``_1`` suffix (for example ``OIII_5007``). To sum all components of a
line, use ``line_groups``:

.. code-block:: python

   group = result.spectrum.line_groups["Hb_br"]
   group.component_names              # ("Hb_br_1", "Hb_br_2", ...)
   hb_total_flux_draws = group.total_flux_w_m2

With several input spectra, ``observations`` separates the model by spectrum and
includes the data, errors, mask and residuals:

.. code-block:: python

   sdss = result.spectrum.observations[0]
   sdss.instrument
   sdss.observed_flux_mjy
   sdss.model_flux_mjy
   sdss.residual_mjy

The same interface is available on a prediction, which can limit the number of
evaluated draws:

.. code-block:: python

   prediction = result.predict(n_draws=200)
   prediction.spectrum.line_groups["Hb_br"]

It is also rebuilt after loading a saved fit with ``jaxsedfit.load_result(...)``.
``fitter.plot_spectrum()`` plots the spectrum, the model components and the
residuals. :doc:`outputs` lists every spectral output with its units.
