Host galaxy
===========

The host-galaxy model is controlled by :class:`jaxsedfit.GalaxyConfig`. It
samples the stellar mass, metallicity, dust and star-formation history (SFH).

Stellar populations
-------------------

.. code-block:: python

   from jaxsedfit import GalaxyConfig

   cfg.galaxy = GalaxyConfig(
       fit_host=True,
       host_sfh_model="delayed",
       dsps_ssp_fn="tempdata.h5",
       ssp_imf="kroupa_2001",
       ssp_metallicity_coordinate="absolute_log10_z",
       ssp_solar_metallicity=0.019,
       rest_wave_min=100.0,
       rest_wave_max=3.0e6,
       n_wave=1024,
   )

``ssp_imf`` and ``ssp_metallicity_coordinate`` declare the provenance of the
loaded SSP library; they do not regenerate it. The IMF declaration also selects
the matching DSPS surviving-mass calibration, so it must describe the SSP file
accurately. The public DSPS FSPS-v3.2 file from :doc:`installation` was generated
with the FSPS default Kroupa (2001) IMF. Supported IMFs are ``chabrier_2003``,
``salpeter_1955``, ``kroupa_2001`` and ``van_dokkum_2008``; supported metallicity
coordinates are ``absolute_log10_z`` and ``log10_z_over_zsun``. Custom IMFs need an
SSP format that supplies its own surviving-mass fractions and are not
approximated.

Other useful settings:

``fit_host``
   Disable only for AGN-only experiments. At least one of ``fit_host`` or
   ``agn.fit_agn`` must be true.

``n_wave``
   The size of the internal rest-frame wavelength grid. Larger values are more
   faithful for detailed spectra but slower.

``stellar_metallicity`` and ``stellar_metallicity_scatter``
   The stellar metallicity (absolute Z, 0.019 by default) and the lognormal scatter
   of the metallicity distribution in dex (0 by default). With zero scatter, the SSPs
   are interpolated linearly in log Z between the two nearest grid metallicities.

``ssp_template_fwhm_angstrom``
   The rest-frame FWHM resolution of the SSP templates: 2.5 Å by default, for
   MILES-based FSPS libraries. Set it to match your SSP file, or ``None`` to ignore
   the template resolution.

``use_energy_balance``, ``dust_model``, ``dust_alpha`` and ``dust_umin``
   Control the host's infrared dust emission; see `Dust emission`_. Disable it only
   for debugging or deliberately dust-free comparisons.

Star-formation history
----------------------

``host_sfh_model`` selects the SFH:

``"delayed"`` (default)
   A delayed-:math:`\tau` SFH. Low-dimensional and usually the most stable choice
   for broadband SEDs.

``"delayed_burst"``
   Adds a recent burst to the delayed-:math:`\tau` SFH. Recommended when a spectrum
   resolves the host's continuum shape (see :doc:`spectroscopy`).

``"diffstar"``
   The Diffstar parameterization.

By default the delayed SFHs use GRAHSP-like priors on the SFH age and ``tau``:
log-uniform from about 160 Myr to 10 Gyr (or the age of the Universe) and from 0.1 to
10 Gyr. :doc:`likelihood` lists all default priors, including the burst's. Flat
priors on age and ``tau`` are not flat in derived quantities: they imply a fairly
informative prior on the specific star-formation rate. When the photometry does not
constrain the SFH well, you can put the prior on the sSFR (current SFR per formed
stellar mass, in yr\ :sup:`-1`) instead:

.. code-block:: python

   cfg.galaxy.sfh_prior = "ssfr_uniform"          # default: "age_tau"
   cfg.galaxy.ssfr_prior_range = (-14.0, -8.0)    # log10 sSFR / yr^-1

This samples ``log_sfh_ssfr`` uniformly in that range (or from a prior set on
``cfg.prior_config.host.log_sfh_ssfr``), draws the SFH age log-uniformly up to the
largest age that can still reach that sSFR, and solves for ``tau``. With
``"delayed_burst"``, the burst parameters keep their usual priors and ``tau`` is
chosen so that the total (main + burst) sSFR equals the sampled value; where the
burst alone already exceeds it, the total sSFR is higher than sampled. Priors on
``log_sfh_age_gyr`` or ``log_sfh_tau_gyr`` cannot be combined with this mode, and
it does not apply to Diffstar.

Dust attenuation
----------------

The host attenuation curve defaults to the GRAHSP broken power law. For rest-frame
UV photometry you can switch to the Noll et al. (2009) modified Calzetti curve,
which adds the 2175 Å bump and a variable slope:

.. code-block:: python

   cfg.galaxy.attenuation_curve = "noll2009"      # default: "grahsp"

The curve is ``[k_Calzetti + D(E_b)] (lambda / 5500 A)^delta``, renormalized so that
``ebv_gal`` stays an E(B-V). The bump amplitude is tied to the slope by Kriek &
Conroy (2013), ``E_b = 0.85 - 1.9 delta``, so the only new parameter is
``dust_delta`` (default prior: normal with mean -0.2 and width 0.3, truncated to
[-0.8, 0.4]; override it with ``cfg.prior_config.host.dust_delta``). This curve also
applies to the torus and the host contribution to Type 2 and 3 AGN attenuation.
The Type 1 disk uses the GRAHSP curve with ``ebv_agn`` alone (see :doc:`agn`).

By default all stars and the nebular emission see the same screen. Young stars and
their emission lines are usually more reddened, because they are still in their
birth clouds. With differential attenuation, stars younger than
``nebular.young_age_cut_myr`` (10 Myr) and the nebular emission see an extra screen,
so that their total E(B-V) is ``ebv_gal / old_to_young_ebv_ratio``:

.. code-block:: python

   cfg.galaxy.differential_attenuation = True     # default: False
   cfg.galaxy.old_to_young_ebv_ratio = 0.44       # Calzetti et al. (2000)

``ebv_gal`` stays the screen of the older stars and the torus. The
extra absorbed light is added to the dust energy balance. The total E(B-V) of the
young stars is reported as ``ebv_gal_young_fit``.

When nebular processing is enabled, only the fraction ``nebular.f_esc`` of
stellar light below 912 Angstrom reaches the screens. The remainder has
already ionized gas or heated dust in H II regions. The fraction
``nebular.f_dust`` goes directly into the dust luminosity once. The extra
screen absorbs light from the surviving young stars and from the emitted
nebular continuum and lines. The same 912 Angstrom boundary applies on the
SED grid and on the native spectral pixels. Setting ``nebular.emission=False``
suppresses the nebular emission but retains ionizing absorption. Setting
``nebular.enabled=False`` passes all stellar light to the screens.

Dust emission
-------------

The starlight that the host's dust absorbs is re-emitted in the infrared (energy
balance, as in CIGALE and GRAHSP). The absorbed luminosity is

.. math::

   L_{\rm dust} = \int \left( L_\lambda^{\rm host} - L_\lambda^{\rm host,\,att} \right) d\lambda
   + \sum_i L_i^{\rm line} \left( 1 - 10^{-0.4\,A_i} \right)
   + L_{\rm ion,\,dust},

where :math:`L_\lambda^{\rm host}` is the stellar and nebular continuum after
ionizing absorption and before the screens,
:math:`L_\lambda^{\rm host,\,att}` the same after the host screen (and the
birth-cloud screen, with differential attenuation), :math:`L_i^{\rm line}` and
:math:`A_i` the luminosity and attenuation of each nebular line, and
:math:`L_{\rm ion,\,dust}` the ionizing luminosity absorbed by dust inside H II
regions (``nebular.f_dust``). This luminosity is spread over an infrared template
normalized to unit integrated luminosity, so the dust emits exactly
:math:`L_{\rm dust}`, reported as ``log_dust_luminosity_fit``. The dust emission
itself is not attenuated.

``cfg.galaxy.dust_model`` selects the template family:

``"dale2014"`` (default)
   The Dale et al. (2014) star-forming templates (the set without an AGN), with the
   stellar emission removed and zero below 2 µm. One parameter, ``dust_alpha``, is
   the power-law index of the dust mass heated by each radiation intensity,
   :math:`dM_{\rm dust} \propto U^{-\alpha}\, dU`. Smaller values mean more intensely
   heated, warmer dust, peaking at shorter wavelengths. Templates are interpolated
   linearly in ``dust_alpha``; the default prior is uniform from 0.75 to 2.75, the
   range of the GRAHSP and CIGALE grid.

``"dl07"``
   The Draine & Li (2007) model with the FSPS and Prospector shape constants:
   PAH mass fraction 2.5%, :math:`U_{\max} = 10^6`, :math:`\gamma = 0.01` and
   :math:`\alpha = 2`. One parameter, ``dust_umin``, is the minimum radiation
   intensity heating the diffuse dust (default prior uniform from 0.1 to 25).

.. code-block:: python

   cfg.galaxy.dust_model = "dl07"            # default: "dale2014"
   cfg.galaxy.use_energy_balance = True      # False: no host dust emission

With ``use_energy_balance=False`` the host has no infrared dust emission, and
``dust_alpha`` and ``dust_umin`` are fixed at their configured values (2.0 and 1.0).

AGN light absorbed by either dust screen (``ebv_gal`` or ``ebv_agn``) is not added to
:math:`L_{\rm dust}`: the AGN's infrared emission is the empirical torus described in
:doc:`agn`. Without photometry at rest-frame wavelengths of tens of microns, the
template shape (``dust_alpha`` or ``dust_umin``) is set mostly by its prior, while
:math:`L_{\rm dust}` is still fixed by the attenuation.

Stellar kinematics
------------------

``fit_host_kinematics=True`` fits the host's velocity offset and velocity
dispersion in spectroscopic fits. When a spectrum sets ``resolving_power``, the host
model on that spectrum is convolved with
``sqrt(sigma*^2 + sigma_inst^2 - sigma_template^2)``, so ``gal_sigma_kms`` is the
intrinsic dispersion; without a resolving power it is an effective broadening. It
has no effect on photometry-only fits.

Nebular emission
----------------

Host nebular emission is configured with :class:`jaxsedfit.NebularConfig`:

.. code-block:: python

   from jaxsedfit import NebularConfig

   cfg.nebular = NebularConfig(
       enabled=True,
       emission=True,
       logU=-2.0,
       zgas=0.019,
       ne=100.0,
       f_esc=0.0,
       f_dust=0.0,
       lines_width=300.0,
   )

By default ``logU``, ``zgas`` and ``ne`` are fixed to the GRAHSP-like values
``-2.0``, ``0.019`` and ``100 cm^-3``. The gas and stellar metallicities are tied
(``cfg.galaxy.tie_stellar_nebular_metallicity = True``): one value sets both, so a
prior on ``zgas`` also frees the stellar metallicity. Put a shared prior on either
``prior_config.nebular.zgas`` or ``prior_config.host.gal_lgmet``, not both, or set
the tie to ``False`` to fit the gas metallicity on its own. With
``zgas=None`` the configured stellar metallicity is used for both.

Only add priors for ``logU``, ``zgas`` or ``ne`` when the data can constrain them.
They must be ``Normal`` or ``TruncatedNormal``; the sampled values are kept inside the
template grid:

.. code-block:: python

   from numpyro import distributions as dist

   cfg.prior_config.nebular.logU = dist.Normal(-2.0, 0.3)
   cfg.prior_config.nebular.zgas = dist.TruncatedNormal(
       loc=0.02, scale=0.01, low=1.0e-4, high=0.05
   )

The packaged nebular templates are interpolated over metallicity, ionization
parameter and density, so off-grid values stay smooth for gradient-based
inference.

``cfg.likelihood.use_local_line_photometry`` integrates emission lines through each
filter on a local high-resolution grid. Keep it on for science fits; turning it off
removes these line corrections and can make a quick test easier to sample.
