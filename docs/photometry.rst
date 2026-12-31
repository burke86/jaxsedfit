Photometry and apertures
========================

Photometry inputs
-----------------

:class:`jaxsedfit.PhotometryData` carries the fluxes and errors, in mJy, and
optional per-point metadata:

.. code-block:: python

   from jaxsedfit import PhotometryData

   cfg.photometry = PhotometryData(
       filter_names=["g_sdss", "r_sdss", "i_sdss", "W1", "W2"],
       fluxes=[0.48, 0.73, 0.86, 1.9, 1.6],
       errors=[0.04, 0.05, 0.06, 0.08, 0.08],
       is_upper_limit=[False, False, False, False, False],
       psf_fwhm_arcsec=[1.4, 1.3, 1.3, 6.1, 6.8],
       aperture_diameter_arcsec=[None, None, None, None, None],
       photometry_method=["psf", "psf", "psf", "profile", "profile"],
   )

``is_upper_limit``
   Marks one-sided photometric constraints.

``time_averaged``
   An optional boolean per measurement. Mark a flux ``True`` when it is a
   mean over multiple epochs. The default is ``False`` for every row.
   For example, use ``[True, False]`` for a light-curve mean and a catalog
   measurement through the same filter. Both can use PSF photometry.
   All usable time averages within a fit share one fitted fractional
   width across passbands (see :doc:`likelihood`).

``psf_fwhm_arcsec``
   The effective PSF size of each point. Used by the aperture model below.

``aperture_diameter_arcsec``
   The aperture diameter, when a catalog flux comes from a known circular
   aperture. Takes precedence over ``psf_fwhm_arcsec``.

``photometry_method``
   Provenance: ``psf`` for point-source/PSF photometry, ``profile`` for
   profile-fit photometry such as AllWISE ``W?mag``, ``aperture`` for an explicit
   fixed aperture, ``auto`` for Kron/AUTO-like photometry,
   ``model``/``cmodel``/``petrosian`` for extended-source model measurements, and
   ``catalog`` when the aperture semantics are unknown. With the host-capture
   model on, ``profile``, ``auto``, ``model``, ``cmodel`` and ``petrosian``
   measurements are treated as total light (see below); otherwise it is recorded
   for plots and checks.

Filters
-------

``filter_names`` refers to the packaged transmission curves; :doc:`filters`
lists them with their aliases (for example ``u_sdss``, ``J_2mass`` or ``W1``).
Packaged curves are converted from photon response to the internal energy-response
convention before synthetic photometry. Custom curves can be supplied directly:

.. code-block:: python

   from jaxsedfit import FilterCurve, FilterSet

   cfg.filters = FilterSet(
       curves=[
           FilterCurve(
               name="my_filter",
               wave=[4000.0, 5000.0, 6000.0],
               transmission=[0.0, 1.0, 0.0],
           )
       ]
   )

Photometry from different apertures
-----------------------------------

SED photometry often mixes measurements that see different amounts of an extended
host: SDSS PSF fluxes, 2MASS point-source photometry, fixed apertures, catalog
model or ``AUTO`` fluxes, and sometimes a fiber or slit spectrum. ``jaxsedfit``
handles this with an empirical host-capture model. It is on by default
(``cfg.likelihood.use_host_capture_model``) and acts only on measurements with
aperture or PSF metadata. Bands without a ``photometry_method`` label, or labeled
``catalog`` or ``unknown``, and without a PSF or aperture size are treated as total
flux. Only bands labeled ``psf``, ``aperture`` or ``fiber`` without a size get a
free captured fraction.

The model builds the intrinsic source first, then gives each measurement its own
captured fraction :math:`\eta` of the **extended** components: stellar light, host
dust and stellar nebular emission. The **compact** components, the AGN
continuum and its broad- and narrow-line emission, are fully captured. The model flux in
band :math:`b` is

.. math::

   F_b^{\rm model} = F_b^{\rm compact} + \eta_b F_b^{\rm extended}.

For circular apertures, the captured fraction depends on an effective radius :math:`r_b` of the
measurement and on one fitted host size :math:`r_{\rm host}`, the radius at which
half the extended light is captured:

.. math::

   \eta_b = \frac{r_b^2}{r_b^2 + r_{\rm host}^2}.

This is a logistic function of :math:`\ln r_b` with a fixed slope of 2. The prior on
:math:`r_{\rm host}` is :math:`\ln (r_{\rm host}/{\rm arcsec}) \sim
\mathcal{N}(\ln 3, 1)`; it is the output ``log_host_capture_scale_arcsec``. Each
measurement's radius comes from its metadata and ``photometry_method``:

* with ``aperture_diameter_arcsec``, :math:`r_b` is half the diameter;
* otherwise, with ``psf_fwhm_arcsec``, :math:`r_b` is the Gaussian PSF's effective
  radius, :math:`\sqrt{2}\,{\rm FWHM}/2.355 \approx 0.6\,{\rm FWHM}`. For PSF
  photometry this gives the host fraction recovered by a centered Gaussian PSF
  fit, :math:`\eta_b = 1 - a\,e^{a} E_1(a)` with
  :math:`a = r_{\rm host}^2 / (2 r_b^2)`. Bands explicitly identified as
  aperture or fiber measurements still use the physical circular capture law.
* bands whose ``photometry_method`` is a total-light measurement (``profile``,
  ``auto``, ``model``, ``cmodel`` or ``petrosian``) capture all the extended light,
  :math:`\eta_b = 1`, whatever their sizes;
* any other band without a size gets its own free capture fraction, with a uniform
  prior between 0 and 1 (output ``missing_psf_host_capture_fraction``).

For example, for SDSS PSF photometry, 2MASS point-source photometry and AllWISE
profile-fit photometry:

.. code-block:: python

   cfg.photometry = PhotometryData(
       filter_names=[
           "u_sdss", "g_sdss", "r_sdss", "i_sdss", "z_sdss",
           "J_2mass", "H_2mass", "Ks_2mass", "W1", "W2",
       ],
       fluxes=[...],
       errors=[...],
       photometry_method=[
           "psf", "psf", "psf", "psf", "psf",
           "psf", "psf", "psf", "profile", "profile",
       ],
       psf_fwhm_arcsec=[
           1.4, 1.4, 1.4, 1.4, 1.4,
           2.5, 2.5, 2.5, 6.08, 6.84,
       ],
   )

Here the SDSS and 2MASS points capture the host according to their PSF sizes, and
the WISE points, as profile-fit photometry, count as total light. Small-PSF optical
points can therefore see less host light than the infrared points while the model
keeps one intrinsic source.

A spectrum gets its own capture fraction in the same way, from the
``aperture_diameter_arcsec`` or ``psf_fwhm_arcsec`` of its
:class:`jaxsedfit.SpectroscopyData` (for example a 3 arcsec SDSS fiber); a spectrum
with neither captures all the light. :doc:`spectroscopy` describes the other
spectrum calibration terms, and :doc:`likelihood` lists all calibration and
error-model terms.

Same-visit aperture contrast
----------------------------

A circular aperture and a PSF fit on the same image can constrain the host
size. Supply their difference in observed mJy after calibrating the aperture
to a point source. The filter must appear exactly once in the photometry.
For example, with a 3 arcsec diameter aperture in the SDSS i band,

.. code-block:: python

   from jaxsedfit import ApertureContrast

   cfg.photometry.aperture_contrast = ApertureContrast(
       filter_name="i_sdss",
       difference_mjy=aperture_mjy / star_fraction - psf_mjy,
       scale_mjy=contrast_scale_mjy,
       point_source_fraction=star_fraction,
       psf_fwhm_arcsec=visit_fwhm_arcsec,
       diameter_arcsec=3.0,
   )

Measure ``star_fraction`` as the aperture-to-PSF flux ratio of nearby stars.
The aperture may have been smoothed, so the model infers its Gaussian blur
from this ratio and uses the visit FWHM separately for the PSF fit.
The compact source cancels. The prediction is the total host flux in the
observed frame times the difference between the two calibrated host responses.
If the fit corrects for Milky Way extinction, it restores that attenuation
for this prediction. Request ``aperture_contrast_mjy`` as an extra prediction site.

A supplied contrast requires a fitted host and active host capture. It adds a
normalized Student-t log likelihood with four degrees of freedom to the
photometric likelihood. The band-only chi-square diagnostics stay unchanged.
Supply the scale of the **difference**, accounting for correlated aperture and
PSF errors and uncertainty in the stellar calibration. For a Student-t with
four degrees of freedom the standard deviation is the scale times the square
root of two. Exclude that visit from the corresponding mean flux and error.
The model assumes the contrast is independent of the remaining photometry.
