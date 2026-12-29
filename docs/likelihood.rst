Likelihood and priors
=====================

Full likelihood
---------------

A fit samples or optimizes the log posterior

.. math::

   \ln p(\theta \mid D) = \ln \pi(\theta) + \ln \mathcal{L}_{\rm phot}(\theta)
   + \ln \mathcal{L}_{\rm spec}(\theta) + {\rm const},

where :math:`\theta` holds every fitted parameter, physical and nuisance, and
:math:`\pi(\theta)` is the product of their priors (see `Priors`_), including a
tabulated redshift prior when one is given. A photometry-only fit has no
:math:`\mathcal{L}_{\rm spec}`, and a spectrum-only fit no
:math:`\mathcal{L}_{\rm phot}`.

**Photometry.** For bands :math:`b` with observed flux :math:`F_b^{\rm obs}`,
catalog error :math:`\sigma_b` and model flux :math:`F_b(\theta)`:

.. math::

   \ln \mathcal{L}_{\rm phot} = \sum_{b\,\in\,{\rm detections}}
   \ln t_\nu\!\left( F_b^{\rm obs} - F_b \,;\, \sigma_{{\rm eff},b} \right)
   + \sum_{b\,\in\,{\rm upper\ limits}}
   \ln T_\nu\!\left( \frac{F_b^{\rm obs} - F_b}{\sigma_{{\rm eff},b}} \right),

with the Student-t density and its cumulative distribution

.. math::

   t_\nu(r; \sigma) = \frac{\Gamma\!\left(\frac{\nu+1}{2}\right)}
   {\Gamma\!\left(\frac{\nu}{2}\right) \sqrt{\nu \pi}\, \sigma}
   \left( 1 + \frac{r^2}{\nu \sigma^2} \right)^{-\frac{\nu+1}{2}},
   \qquad
   T_\nu(x) = \int_{-\infty}^{x} t_\nu(r; 1)\, dr,

:math:`\nu` = ``student_t_df`` (5). For an upper limit, :math:`F_b^{\rm obs}` is the
limiting flux, and the likelihood is the probability that the measurement falls
below it. With ``likelihood_family="gaussian"``, :math:`t_\nu` and :math:`T_\nu` are the
normal density and cumulative distribution. The effective variance is

.. math::

   \sigma_{{\rm eff},b}^2 = \sigma_b^2
   + \left( w_{\rm sys} F_b \right)^2
   + \left( w_{\rm AGN} F_b^{\rm AGN} \right)^2
   + {\rm NEV}(L_{\rm bol}) \left( F_b^{\rm var} \right)^2
   + \left( s_{\rm neb} F_b^{\rm neb} \right)^2
   \; [ + \text{optional terms} ],

where :math:`F_b^{\rm AGN}` is the AGN part of the model flux (disk, torus and AGN
emission features), :math:`F_b^{\rm var}` its variable part weighted by the
response of each AGN part (see ``variability_uncertainty`` below) and
:math:`F_b^{\rm neb}` the host nebular-line flux in the band.
`Photometric likelihood`_ describes each term.

**Spectra.** For pixels :math:`p` of all spectra, with observed flux :math:`D_p`,
quoted error :math:`e_p`, model :math:`M_p(\theta)`, Fe II model
:math:`M_p^{\rm Fe}(\theta)` and the gray scale :math:`s` of the pixel's spectrum:

.. math::

   \ln \mathcal{L}_{\rm spec} = \sum_{p\,\in\,{\rm mask}}
   \ln t_{\nu_s}\!\left( D_p - s M_p \,;\, \sigma_p \right),
   \qquad
   \sigma_p^2 = e_p^2 + \left( f_{\rm jit}\, s M_p \right)^2
   + \left( f_{\rm Fe}\, s M_p^{\rm Fe} \right)^2 + a_{\rm jit}^2,

with :math:`\nu_s` = ``spectrum_student_t_df`` (5). `Spectral likelihood`_
describes the jitter terms, and :doc:`spectroscopy` the scale and the model.

Points with a non-finite model, flux or variance add :math:`-10^6` each instead of a
likelihood term, so invalid regions of parameter space are rejected.

For each model evaluation, ``sed_chi2`` sums squared residuals over photometric
detections and ``spectroscopy_chi2`` over valid spectral pixels. Both use the
model prediction and scale from the likelihood, including fitted per-band
uncertainties and spectral jitter. Upper limits still enter the likelihood.
The joint statistic adds both sums before dividing by the combined count.

Plots report :math:`\chi^2/N`, the mean squared residual of the plotted model
in likelihood-scale units, using the plotted subset. With posterior draws,
this uses the median model and median scale at each point. It can differ
from the median of the per-draw diagnostic.

For Student t errors the scale differs from the standard deviation. At the
true parameters the expected squared standardized residual for
:math:`\nu > 2` is :math:`\nu/(\nu-2)`. These diagnostics have no parameter
count subtraction and provide no formal goodness-of-fit p-value.

Loading an older bundle with fixed diagnostic floors invalidates the stored
diagnostics. Regenerate predictions from the saved draws and reassess quality
thresholds before comparing them with older catalog values.

Calibration and error-model terms
---------------------------------

Besides the physical model, a fit includes terms for flux calibration, apertures and
model error. This table lists them all; the sections below and the linked pages
describe each one.

.. list-table::
   :header-rows: 1
   :widths: 24 30 22 24

   * - Term
     - What it does
     - Default
     - Where
   * - ``systematics_width``
     - Fractional model error on every photometric point
     - fitted, about 10%
     - below
   * - ``agn_systematics_width``
     - Fractional error on the AGN part of each photometric point
     - fitted, about 20%
     - below
   * - AGN variability
     - Variance from non-simultaneous photometry of a variable AGN
     - on
     - below
   * - Spectral jitter
     - Extra spectral error: a fraction of the model and of Fe II, plus a constant
     - fitted fraction
     - below
   * - Host capture
     - Fraction of the extended host seen by each aperture, PSF or fiber
     - off
     - :doc:`photometry`
   * - Spectrum scale
     - Gray scale factor per spectrum
     - on with photometry
     - :doc:`spectroscopy`
   * - Spectral tilt
     - Power-law calibration of all spectral components
     - on
     - :doc:`spectroscopy`
   * - Instrumental resolution
     - Line-spread function of each spectrum
     - from ``resolving_power``
     - :doc:`spectroscopy`
   * - Milky Way extinction
     - Dereddening with the SFD maps (``Observation.apply_mw_deredden``)
     - off
     - :doc:`installation`

Photometric likelihood
----------------------

.. code-block:: python

   cfg.likelihood.likelihood_family = "student_t"   # or "gaussian"
   cfg.likelihood.student_t_df = 5.0

The default Student-t likelihood (5 degrees of freedom) is more tolerant of outlying
catalog points than a Gaussian. Upper limits (``is_upper_limit``) use a one-sided
likelihood. With the host-capture model, the data are compared with the
aperture-captured model flux (see :doc:`photometry`).

Mark each measurement averaged over multiple epochs with
``PhotometryData.time_averaged``. All usable marked measurements in the fit
share one fractional width ``s_mean``, regardless of passband. The prior
is a normal distribution centered on 0.05 with standard deviation 0.02,
truncated below at zero. A fit with no usable means has no such parameter.

For a marked mean with total model flux :math:`F_i`, the term
:math:`(s_{\rm mean} F_i)^2` replaces the usual systematics, AGN template
mismatch and epoch variability contributions to the variance. The quoted
uncertainty and other variance terms remain. The normalized likelihood,
upper limits and residuals use the same scale. Ordinary measurements retain
all their usual variance terms, including when observed in the same filter.

Loading a historical posterior maps the original ``s_sdss`` draws to
``s_mean`` and preserves their original scope. For those fits only marked
SDSS rows used the width, or all five SDSS bands if the archive lacked
temporal metadata. Archives missing required width draws retain their
samples. Regenerating their predictions requires the original model.

The variance terms in `Full likelihood`_:

``systematics_width`` (:math:`w_{\rm sys}`)
   Model error, proportional to the model flux as in GRAHSP, so that broadband
   photometry does not constrain the model more tightly than the templates justify.
   With ``fit_systematics_width=True`` (default) it is fitted with a prior near 10%,
   between 7% and 15%; otherwise it is fixed at ``systematics_width`` (0.10).

``agn_systematics_width`` (:math:`w_{\rm AGN}`)
   Extra error on the AGN contribution, for mismatch of the AGN templates. With
   ``fit_agn_systematics_width=True`` (default) it is fitted with a log-normal prior
   around ``agn_systematics_width_prior_scale`` (0.20).

``variability_uncertainty``
   For AGN variability between photometric epochs: the normalized excess variance
   of Simm et al. (2016), :math:`{\rm NEV}_{\rm S16} = 10^{-1.43 - 0.74\,(\log L_{\rm bol}
   - 45)}` with :math:`L_{\rm bol}` in erg s\ :sup:`-1`, smoothly capped at
   ``agn_nev`` (0.1): :math:`{\rm NEV} = \left( {\rm NEV}_{\rm S16}^{-8} +
   {\rm agn\_nev}^{-8} \right)^{-1/8}`. On by default.

   The AGN parts do not vary by the same fraction. With :math:`\ln A` the log
   amplitude at 5100 Å rest, the disk varies by
   :math:`\ln A\,(\lambda_{\rm rest}/5100\,{\rm Å})^{-\delta}` (bluer when brighter,
   ``agn_variability_index`` :math:`\delta` = 0.5), and the broad lines, Fe II,
   Balmer continuum and torus by :math:`\eta_c \ln A`, with responsivities
   :math:`\eta_c` from ``agn_variability_responsivity``. The narrow lines do not
   vary. The variance term uses
   :math:`F_b^{\rm var} = (\lambda_b/5100\,{\rm Å})^{-\delta} F_b^{\rm disk}
   + \sum_c \eta_c F_b^{c}`, at the rest wavelength :math:`\lambda_b` of the band,
   which treats each band as a separate epoch (catalog coadds). The responsivity
   defaults and sources are listed in ``LikelihoodConfig``.

``local_nebular_line_uncertainty_dex`` (:math:`s_{\rm neb}`)
   With ``use_local_line_photometry`` (default) and nebular emission on, the host
   nebular-line flux in each band carries an error of
   :math:`s_{\rm neb} = 10^{0.3} - 1 \approx 1`, i.e. 0.3 dex, for line-strength
   mismatch.

Optional terms, off by default:

``attenuation_model_uncertainty``
   Adds :math:`(u_b F_b)^2`, which grows as the band's dust transmission
   :math:`\mathcal{T}_b` (attenuated over intrinsic flux) falls:
   :math:`u_b = \min\!\left(10^{-4 - 2\log_{10}(\mathcal{T}_b + 10^{-4})}, 0.1\right) /
   \mathcal{T}_b`. Heavily attenuated bands count for less.

``lyman_break_uncertainty``
   Gives bands with a rest-frame pivot below 1500 Å a variance of
   :math:`(10^8 F_b)^2`, which removes them from the fit.

Spectral likelihood
-------------------

Spectra use a Student-t likelihood with ``spectrum_student_t_df`` degrees of
freedom (5 by default); `Full likelihood`_ gives it in full. The quoted spectral
errors are not assumed correct: as in ``jaxqsofit``, three terms are added to them in
quadrature,

* ``frac_jitter`` (:math:`f_{\rm jit}`) times the model, fitted (prior
  HalfNormal(0.02));
* ``frac_fe_jitter`` (:math:`f_{\rm Fe}`) times the Fe II model, fixed at 0.20, for
  Fe II template mismatch;
* ``add_jitter`` (:math:`a_{\rm jit}`), a constant, 0 by default.

``spectroscopy_chi2`` and the related outputs use the same variance (see
:doc:`outputs`).

Priors
------

Priors are NumPyro distributions set through :class:`jaxsedfit.PriorConfig`. Only
the fields you set change; everything else keeps its default.

.. code-block:: python

   import numpy as np
   from numpyro import distributions as dist

   cfg.prior_config.stellar_mass = dist.Normal(10.5, 0.5)
   cfg.prior_config.host.log_ebv_gal = dist.TruncatedNormal(
       loc=np.log(0.08), scale=0.5, low=np.log(1.0e-4), high=np.log(2.0)
   )
   cfg.prior_config.agn.log_fcov = dist.TruncatedNormal(
       loc=np.log(0.3), scale=0.5, low=np.log(0.01), high=np.log(0.95)
   )
   cfg.prior_config.likelihood.log_systematics_width = dist.TruncatedNormal(
       loc=np.log(0.10), scale=0.15, low=np.log(0.05), high=np.log(0.20)
   )

``log_*`` parameters other than ``log_stellar_mass`` use the natural logarithm (see
:doc:`outputs`).

Default priors
~~~~~~~~~~~~~~

These are the priors used when ``cfg.prior_config`` leaves a field unset. "ln" and
"log-uniform" refer to the natural logarithm; stellar mass is in log10. A parameter
marked "fixed" is not fitted unless you give it a prior.

.. list-table:: Host
   :header-rows: 1
   :widths: 30 70

   * - Parameter
     - Default prior
   * - ``log_stellar_mass``
     - For type 1 quasar hosts, Normal with mean 10.8 and standard deviation
       0.5, together with the smooth UV weights described below. For other
       galaxies, Student-t with 5 degrees of freedom, center 10 and scale 2 (log10 M\ :sub:`☉`)
   * - ``log_sfh_age_gyr``
     - Log-uniform from 10\ :sup:`-0.8` Gyr (about 160 Myr) to 10 Gyr or the age of
       the Universe at the redshift, whichever is smaller
   * - ``log_sfh_tau_gyr``
     - Log-uniform from 0.1 to 10 Gyr
   * - burst (``host_sfh_model="delayed_burst"``)
     - Mass fraction log-uniform from 10\ :sup:`-4` to 0.2; age log-uniform from
       10 Myr to the smaller of the SFH age and 500 Myr; e-folding time log-uniform
       from 10 to 200 Myr
   * - ``log_sfh_ssfr`` (``sfh_prior="ssfr_uniform"``)
     - Uniform in log10 sSFR over ``galaxy.ssfr_prior_range`` (−14 to −8); see
       :doc:`host`
   * - ``gal_lgmet``, ``gal_lgmet_scatter``
     - Fixed at ``galaxy.stellar_metallicity`` (0.019) and
       ``galaxy.stellar_metallicity_scatter`` (0)
   * - ``ebv_gal``
     - Constant density in E(B−V) below 0.01 mag, then proportional to 1/E up to 10 mag
   * - ``dust_delta`` (``attenuation_curve="noll2009"``)
     - Normal(−0.2, 0.3) truncated to [−0.8, 0.4]
   * - ``dust_alpha`` (Dale et al. 2014 dust)
     - Uniform from 0.75 to 2.75
   * - ``dust_umin`` (Draine & Li 2007 dust)
     - Uniform from 0.1 to 25
   * - ``gal_v_kms``, ``gal_sigma_kms`` (``fit_host_kinematics``, spectra only)
     - Normal(0, 150) and HalfNormal(150), in km/s
   * - nebular ``logU``, ``zgas``, ``ne``
     - Fixed (see :doc:`host`)

**Quasar host light.** When fitting a host together with a type 1 AGN, the
model downweights solutions in which the stellar population supplies unusually
strong escaping UV light. At rest-frame 2800 Å define
:math:`U=\lambda L_{\lambda,\star}/L_\odot` and
:math:`r=L_{\lambda,\star}/L_{\lambda,\mathrm{disk}}`. Both continua include their
dust screens. They exclude nebular light, lines, torus emission, aperture
losses and intergalactic absorption. The internal grid must cover 2800 Å.

.. math::

   q = 3.3 \times 1.09\times10^{-10} \times 10^9\,
       \frac{U}{M_\star/M_\odot}\;\mathrm{Gyr}^{-1},\qquad
   \ln w = -\frac{q}{0.30\,\mathrm{Gyr}^{-1}}
           -\ln\!\left[1+\left(\frac{r}{0.25}\right)^2\right].

The first term uses escaping UV per surviving stellar mass as a proxy for
unobscured specific star formation. The second halves the weight when stars
supply 20% of the combined stellar and disk UV. Both terms are smooth and
enter once per source, regardless of the number of spectra or filters.
An explicit stellar mass distribution changes only the mass prior.

.. list-table:: AGN continuum and torus
   :header-rows: 1
   :widths: 30 70

   * - Parameter
     - Default prior
   * - ``log_agn_amp``
     - Normal with width 3 (ln), centered 4 below a rough estimate of
       λL\ :sub:`λ`\ (5100 Å) from the band nearest rest 5100 Å
   * - ``pl_slope``
     - Normal(−1.85, 0.6) truncated to [−2.7, −1.0]
   * - ``uv_slope``
     - Fixed at 0, as in GRAHSP
   * - ``pl_bend_loc``
     - Normal(1000, 500) Å truncated to [500, 1500] Å
   * - ``pl_bend_width``
     - Normal(5.05, 4.95) truncated to [0.1, 10]
   * - ``pl_cutoff``
     - Fixed at 10\ :sup:`5` Å
   * - ``ebv_agn``
     - Constant density in E(B−V) below 0.01 mag, then proportional to 1/E up to 10 mag (in addition to ``ebv_gal``; see
       :doc:`agn`)
   * - ``fcov``
     - Uniform from 0.05 to 0.95
   * - ``si``
     - Normal(0, 1)
   * - ``cool_lam``, ``hot_lam``
     - Uniform from 10 to 30 µm and from 1 to 5.5 µm
   * - ``cool_width``, ``hot_width``
     - Uniform from 0.2 to 0.65 dex
   * - ``hot_fcov``
     - Log-uniform from 0.04 to 10

.. list-table:: AGN emission features
   :header-rows: 1
   :widths: 30 70

   * - Parameter
     - Default prior
   * - ``broad_lines_strength``
     - Log-uniform from 0.3 to 20 (broadband line template)
   * - ``narrow_lines_strength``
     - Log-normal around 1, width 0.5 (ln)
   * - ``broad_line_width_kms``
     - Log-normal around 3000 km/s, width 0.4 (ln), truncated to 1000–15,000 km/s
   * - ``narrow_line_width_kms``
     - Log-normal around 500 km/s, width 0.3 (ln), truncated to 100–1500 km/s
   * - ``feii_norm``
     - Log-uniform from 0.63 to 31.6, relative to the broad lines (the template's
       mean over 4434–4684 Å is 0.274125, see :doc:`agn`)
   * - ``feii_fwhm``, ``feii_shift`` (``fit_feii_broadening``)
     - Log-normal around 3000 km/s with width 0.3 (ln), and Normal(0, 0.01) in v/c;
       otherwise fixed at 3000 km/s and 0
   * - ``log_feii_op_over_uv``
     - Normal(0, 1). Scales the optical Fe II piece (redward of 3600 Å) by
       ``exp(log_feii_op_over_uv)`` relative to the template's optical-to-UV
       ratio. The UV piece keeps ``feii_norm``
   * - ``balmer_norm``, ``balmer_tau``, ``balmer_vel``
     - Log-normal around 10\ :sup:`-3`, 1 and 1274 km/s, with widths 1, 0.5 and
       0.4 (ln). ``balmer_vel`` is a Gaussian sigma. 1274 km/s is the sigma of a
       3000 km/s FWHM. The ``balmer_vel`` prior is limited to 4247 km/s, the sigma
       of the 10,000 km/s Fe II FWHM limit, so a very broad Balmer continuum
       cannot erase the 3646 Å edge
   * - spectral Fe II (joint fits): ``spectral_feii_norm``, ``_fwhm``, ``_shift``, ``_log_op_over_uv``
     - Log-normal around 10\ :sup:`-3` with width 2 (ln); log-normal around
       3000 km/s with width 0.4 (ln); Normal(0, 0.01) in v/c; Normal(0, 1) for
       the ln optical-to-UV Fe II scale (optical piece redward of 3600 Å)
   * - spectral Balmer continuum: ``spectral_balmer_norm``, ``_tau``, ``_vel``
     - Log-normal around 10\ :sup:`-3`, 1 and 1274 km/s, with widths 2, 0.5 and
       0.4 (ln). ``_vel`` is a Gaussian sigma, limited to 4247 km/s as above
   * - spectral emission lines
     - From the line table (see :doc:`agn`)

.. list-table:: Calibration and error model
   :header-rows: 1
   :widths: 30 70

   * - Parameter
     - Default prior
   * - ``systematics_width``
     - ln-normal around 0.10 with width 0.05, truncated to 0.07–0.15
   * - ``agn_systematics_width``
     - Log-normal around 0.20, width 0.5 (ln)
   * - ``log_host_capture_scale_arcsec``
     - Normal(ln 3, 1), with the host-capture model on
   * - ``missing_psf_host_capture_fraction``
     - Uniform from 0 to 1
   * - ``log_spectrum_scale``
     - Normal with width ``spectrum_scale_prior_sigma_dex`` (0.1 dex)
   * - ``spectral_continuum_tilt``
     - Normal(0, 0.1), with ``agn.fit_spectrum_tilt``
   * - ``frac_jitter``
     - HalfNormal(0.02)
   * - ``frac_fe_jitter``, ``add_jitter``
     - Fixed at 0.20 and 0
   * - ``redshift`` (``redshift_mode="fit"``)
     - Normal around the input redshift with width ``redshift_err`` (at least
       0.001), truncated at zero, or the tabulated prior below

Fitting the redshift
--------------------

To fit the redshift as a photometric redshift, switch the observation mode and
optionally supply a tabulated prior:

.. code-block:: python

   cfg.observation.redshift_mode = "fit"
   cfg.prior_config.redshift.z_grid = [0.08, 0.09, 0.10, 0.11, 0.12]
   cfg.prior_config.redshift.pdf = [0.1, 0.4, 1.0, 0.4, 0.1]

The Fairall 9 photo-z tutorial (:doc:`tutorials`) shows a complete example.
