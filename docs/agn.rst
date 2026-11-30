AGN model
=========

The AGN continuum, torus, emission lines, Fe II and Balmer continuum are
controlled by :class:`jaxsedfit.AGNConfig` and the AGN prior fields.

.. code-block:: python

   from jaxsedfit import AGNConfig

   cfg.agn = AGNConfig(
       fit_agn=True,
       use_powerlaw_disk=True,
       agn_type=1,
       fit_feii_broadening=False,
       fit_balmer_continuum=False,
   )

In a broadband fit, the AGN is a disk power law, a torus, and SED-scale broad and
narrow emission-line corrections. When a spectrum is present, the same
configuration also controls the detailed Fe II, Balmer-continuum and emission-line
model (see :doc:`spectroscopy`); these shared components are evaluated in the
spectrum and projected into the photometry.

AGN type
--------

``agn_type`` selects the empirical emission-line branch used for the broadband
line corrections:

``agn_type=1``
   Broad-line AGN. Includes the broad-line template, the Seyfert-2-like
   narrow-line template, and the SED-scale Fe II and Balmer-continuum components
   when those are enabled.

``agn_type=2``
   Narrow-line AGN (Seyfert 2). No broad lines; the Seyfert-2-like narrow-line
   template. No SED-scale Fe II or Balmer continuum.

``agn_type=3``
   LINER. No broad lines; the LINER narrow-line template. This is a line-ratio
   template choice for low-ionization narrow-line AGN, not a "type 3 quasar".

In joint fits, the lines covered by the spectrum use the detailed spectral line
model; the SED-scale corrections still apply to filters outside the spectral
coverage.

Fe II template
--------------

Every fit (photometry only, spectrum only, and joint) uses one Fe II template,
the composite that jaxqsofit and PyQSOFit use: the UV template of Vestergaard &
Wilkes (2001) below 2200 Å, Salviander et al. (2007) at 2200–3090 Å
(extrapolated under Mg II) and Tsuzuki et al. (2006) at 3090–3500 Å, and the
optical template of Boroson & Green (1992) at 3686–7484 Å. Both files give
rest-frame f\ :sub:`λ` of I Zw 1 in erg s\ :sup:`−1` cm\ :sup:`−2` Å\ :sup:`−1`
on 103.6 km/s pixels. As in jaxqsofit, negative values are set to zero. The
files have no Fe II at 3500–3686 Å; unlike jaxqsofit, which leaves that gap
empty, jaxsedfit fills it with a straight line in f\ :sub:`λ` from the last UV
pixel to the first optical pixel. The Boroson & Green (1992) wavelengths are in
air and the UV piece is in vacuum, as are the line table and SDSS spectra;
jaxsedfit converts the optical piece to vacuum (Morton 2000), a shift of about
+84 km/s that jaxqsofit does not apply. jaxqsofit also scales each piece to its own
99th percentile; here the two pieces keep the files' relative flux scale. The SED-scale Fe II and the spectral Fe II of joint fits use the same
template.
In joint fits, photometric bands outside the spectrum get the same fitted
spectral Fe II as the spectrum (with its optical-to-UV ratio, width and shift),
as the extrapolated emission lines do.

Both pieces share one amplitude, one width and one velocity shift. The optical
piece (redward of 3600 Å rest, inside the gap between the pieces) is
multiplied by ``exp(log_feii_op_over_uv)`` (``spectral_feii_log_op_over_uv``
for the spectral Fe II); at zero the UV-to-optical ratio is the files' one.
One common factor scales both pieces so the mean template value over the
optical Fe II band, 4434–4684 Å rest, is 0.274125, the value of the earlier
default template. An Fe II amplitude therefore sets the same optical Fe II
strength as before, and the amplitude priors are unchanged.

At ``log_feii_op_over_uv = 0``:

- the mean f\ :sub:`λ` over 2200–3090 Å is 2.21 times the mean over
  4434–4684 Å (the earlier default template: 11.2);
- the integrated Fe II flux in the bands of Tsuzuki et al. (2006),
  U1 (2200–2660 Å) over O1 (4400–4700 Å), is 4.0. Tsuzuki et al. measure 1.6
  for I Zw 1 after correcting for Galactic extinction only, and 3.0 after also
  correcting for an intrinsic SMC-like E(B−V) = 0.09 (their Table 8). The prior
  on ``log_feii_op_over_uv``, a standard normal, spans both;
- an optical Fe II equivalent width of 30 Å over 4434–4684 Å comes with a UV
  Fe II equivalent width of about 104 Å over 2200–3090 Å, for a continuum
  f\ :sub:`λ` ∝ λ\ :sup:`−1.5` (about 500 Å with the earlier default template).

``agn.feii_template`` can instead carry inline ``wave``/``lumin`` arrays (with
``wavelength_unit``); ``name`` is then only a label. The earlier built-in
template, ``BruhweilerVerner08`` (Bruhweiler & Verner 2008, from GRAHSP), was
removed: naming it raises an error, and results saved with it need an earlier
jaxsedfit release.

Fe II basis
~~~~~~~~~~~

Instead of one template, ``agn.feii_template`` can hold a K-component Fe II
basis: K nonnegative f\ :sub:`λ` spectra on one rest-frame vacuum wavelength
grid (increasing), each with an intrinsic width of about 900 km/s like the
composite, plus optional ``mean_weights`` (K positive values, equal by
default). Give it inline, with ``wave``, ``basis`` (shape (K, n)) and
``wavelength_unit``, or by name:

.. code-block:: python

   cfg.agn.feii_template = FeIITemplate(name="desi_nmf")
   cfg.agn.feii_template = FeIITemplate(
       name="mine", wave=wave, basis=basis, mean_weights=weights, wavelength_unit="angstrom"
   )

``name="desi_nmf"`` loads ``resources/templates/feii_desi_nmf.npz``, the DESI
Fe II basis: K spectra learned (masked NMF) from Kurucz line-model fits of DESI
quasar spectra, in which the metal blend (Fe II, Fe III, Ti II and Cr II) is one
"Fe II" component. No template enters the basis, so the Fe II is zero outside
its learned rest range (key ``learned_range``). **The file shipped now is
preliminary** (K = 4, trained on all redshift slices, learned range
1306-7721 Å). Use it over about 2000-4000 Å rest. Its optical Fe II
(4400-5500 Å) is weaker than the composite's, and it has spurious peaks below
about 1600 Å. A later training round will replace it.

**Deprecated: the single-template Fe II model.** Fitting with the composite
(``name="jaxqsofit"``, still the default) or with an inline single ``lumin``
template raises a ``DeprecationWarning``; so does the standalone model when it is
given the composite's ``fe_uv_*`` / ``fe_op_*`` arrays without a basis. The
default will switch to ``"desi_nmf"`` and the single-template path will be
removed.

The mean weights are normalized to sum to one. The reference shape is the basis
summed at the mean weights, and one common factor scales all basis spectra so
the reference shape has the mean 0.274125 over 4434–4684 Å, as the composite
does. The Fe II amplitude (``feii_norm``, ``spectral_feii_norm``) keeps its
prior and its meaning at the reference shape.

- **Spectrum-only and joint fits.** In place of the optical-to-UV ratio,
  K − 1 logits ``spectral_feii_basis_logit`` (one vector site, each logit
  Normal(0, 1)) set the basis weights
  :math:`w = {\rm softmax}(\ln m + [\ell_1, \ldots, \ell_{K-1}, 0])`, where
  :math:`m` are the mean weights. The weights are positive, sum to one and equal
  the mean weights at zero logits; they are recorded as
  ``spectral_feii_basis_weights``. The weighted sum of the basis is broadened and
  shifted like a single template, with the shared ``spectral_feii_fwhm`` and
  ``spectral_feii_shift``. Photometric bands in joint fits get the Fe II
  rendered from the same fitted weights, so photometry and spectrum agree.
- **Photometry-only fits.** Band fluxes cannot constrain the Fe II shape, so
  the SED-scale Fe II uses the reference shape (the mean weights). No logits
  and no ``log_feii_op_over_uv`` are sampled.
- **Standalone spectral model** (:func:`jaxsedfit.spectral.model.qso_fsps_joint_model`,
  used by jaxqsofit). Pass ``fe_basis_wave``, ``fe_basis_flux`` and
  ``fe_basis_mean_weights``. The amplitude is ``Fe_norm`` (the prior of
  ``Fe_uv_norm``) and the logits are ``Fe_basis_logit``, with weights
  ``Fe_basis_weights``; ``Fe_FWHM`` and ``Fe_shift`` are shared. The Fe II
  blueward and redward of 3600 Å is reported as the UV and optical Fe II
  models. ``reconstruct_posterior_components`` takes the same three
  arguments.

The composite with its free optical-to-UV ratio is itself a 2-component basis
(UV piece and optical piece). With the default composite, every path keeps its
earlier sample sites, log density and deterministic sites exactly;
``benchmarks/feii_composite_regression.py`` checks that against another
checkout.

Accretion disk and torus
------------------------

The continuum follows GRAHSP: a bent power-law accretion disk and an empirical
torus whose luminosity is tied to the disk's.

**Disk.** The disk is normalized by its luminosity at rest 5100 Å,
``agn_amp`` :math:`= \lambda L_\lambda(5100\,\text{Å})` in W (sampled as
``log_agn_amp``, a natural logarithm). It is a smoothly bent power law,
:math:`L_\lambda \propto \lambda^{\texttt{pl\_slope}}` redward of the bend at
``pl_bend_loc`` (about 1000 Å) and :math:`\propto \lambda^{\texttt{uv\_slope}}`
blueward of it, with the bend's sharpness set by ``pl_bend_width`` and an exponential
cutoff, :math:`1 - e^{-\lambda_c / \lambda}`, at :math:`\lambda_c = 10^5` Å. Both
dust screens attenuate the disk (see `AGN luminosity and reddening`_).

**Torus.** The torus is two log-normal dust bumps, cool and hot, with a silicate
feature:

.. math::

   L_\lambda^{\rm torus}(\lambda) = \frac{2.5\, f_{\rm cov}\, \lambda L_\lambda(5100\,\text{Å})}{12\,\mu{\rm m}}
   \, \frac{S(\lambda)}{S(12\,\mu{\rm m})}
   \left[ 1 + \tanh({\rm si})\, P_{\rm Si}(\lambda) \right],

.. math::

   S(\lambda) = \exp\!\left[ -\left( \frac{\log_{10}(\lambda / \lambda_{\rm cool})}{w_{\rm cool}} \right)^2 \right]
   + h\, \frac{\lambda_{\rm cool}}{\lambda_{\rm hot}}
   \exp\!\left[ -\left( \frac{\log_{10}(\lambda / \lambda_{\rm hot})}{w_{\rm hot}} \right)^2 \right],

.. math::

   P_{\rm Si}(\lambda) = \exp\!\left[ -\tfrac{1}{2} \left( \frac{\lambda - 9.84\,\mu{\rm m}}{1.03\,\mu{\rm m}} \right)^2 \right]
   - 0.29 \exp\!\left[ -\tfrac{1}{2} \left( \frac{\lambda - 14.22\,\mu{\rm m}}{1.16\,\mu{\rm m}} \right)^2 \right].

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Parameter
     - Meaning (default prior)
   * - ``fcov`` (:math:`f_{\rm cov}`)
     - Torus normalization: :math:`\lambda L_\lambda(12\,\mu{\rm m}) = 2.5\, f_{\rm cov}\,
       \lambda L_\lambda(5100\,\text{Å})` before the silicate term, so the default
       range 0.05–0.95 allows 12 µm-to-5100 Å ratios from 0.13 to 2.4. A proxy, not a
       geometric covering factor or a ratio of integrated luminosities.
   * - ``cool_lam``, ``cool_width``
     - Peak wavelength (10–30 µm) and width in dex (0.2–0.65) of the cool bump
   * - ``hot_lam``, ``hot_width``
     - Peak wavelength (1–5.5 µm) and width in dex (0.2–0.65) of the hot bump
   * - ``hot_fcov`` (:math:`h`)
     - Hot-to-cool amplitude ratio, before the common normalization (log-uniform
       from 0.04 to 10)
   * - ``si``
     - Silicate strength: positive for emission near 9.8 µm, negative for
       absorption; ``tanh`` keeps the torus positive (Normal(0, 1))

The hot bump dominates the torus from about 1 to 5 µm rest frame and the cool bump
in the mid-infrared. The torus is not energy-balanced: its luminosity scales with
the *intrinsic* disk luminosity through ``fcov``, independently of the light the
nuclear screen ``ebv_agn`` absorbs. Its own obscuration is part of the template, so
it sees only the host screen ``ebv_gal``.

Because the disk and torus share ``agn_amp``, the torus is the main infrared
constraint on the AGN luminosity. With photometry that stops short of rest-frame
1 µm, it is barely sampled, and an AGN disk can be hard to tell apart from young
stars.

AGN luminosity and reddening
----------------------------

The disk, Fe II, Balmer continuum and AGN emission lines pass through two dust
screens: the host galaxy's (``ebv_gal``, which also attenuates the stars) and an
additional nuclear one (``ebv_agn``). The torus sees only the host screen. The AGN
luminosities therefore come in two versions:

``dereddened``
   Corrected for both screens: the intrinsic luminosity of the model.
   ``log_agn_bol_luminosity_fit`` is this version.

``attenuated``
   Not corrected: what an observer would measure from the AGN continuum, as in
   quasar catalogs that do not correct for reddening, such as the SDSS
   luminosities of Shen et al. (2011).

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - Output
     - Definition
   * - ``log_agn_l5100_dereddened_fit``, ``log_agn_l5100_attenuated_fit``
     - :math:`\lambda L_\lambda` of the AGN disk at rest 5100 Å, in log10(W)
   * - ``log_agn_bol_luminosity_dereddened_fit``, ``log_agn_bol_luminosity_attenuated_fit``
     - :math:`9.26\,\lambda L_{5100}`, in log10(W)
   * - ``agn_transmission_5100_fit``
     - Fraction of the AGN light at 5100 Å that passes both screens

The attenuated value is the dereddened one times ``agn_transmission_5100_fit``.
Luminosities are in W; add 7 to the logarithms for erg s\ :sup:`-1`.

Compare with the version that matches the reference. The Chimera tutorial
(:doc:`tutorials`) is an example: its quasar never passed through the host's dust and its
reference luminosity is not dereddened, so the attenuated luminosity is the right
comparison.

Emission-line table
-------------------

The detailed line model is defined by a table of
:class:`jaxsedfit.LineDefinition` rows, ``cfg.agn.line_table``. Broad lines have
names such as ``Ha_br``, ``Hb_br``, ``MgII_br``, ``CIV_br`` and ``Lya_br``; the
number of Gaussian components of each is set by ``LineDefinition.components``.
Copy the default table, change the rows you want, and assign it before
constructing :class:`jaxsedfit.JAXSEDFit`:

.. code-block:: python

   from dataclasses import replace

   from jaxsedfit import LineDefinition
   from jaxsedfit.spectral.defaults import DEFAULT_LINE_PRIOR_ROWS

   line_table = [LineDefinition.from_mapping(row) for row in DEFAULT_LINE_PRIOR_ROWS]
   line_table = [
       replace(line, components=3)
       if line.name in {"Ha_br", "Hb_br", "MgII_br"}
       else replace(line, components=2)
       if line.name in {"CIV_br", "Lya_br"}
       else line
       for line in line_table
   ]

   cfg.agn.line_table = line_table

The default table includes the strongest narrow lines, such as a single
``OII3728``. ``cfg.agn.include_elg_narrow_lines = True`` adds the narrow lines of
emission-line galaxies: the resolved [O II] 3726, 3729 doublet, [Ne III], narrow
Balmer lines, [O III] 4363 and others. All of these lines belong to the AGN model,
so in a joint fit they also absorb line emission from the host's star formation.

Balmer continuum and high-order Balmer series
---------------------------------------------

Every fit (photometry only, spectrum only, joint, and standalone ``jaxqsofit``)
uses one Balmer model, :mod:`jaxsedfit.balmer`. It has two pieces.

**Balmer continuum.** The GRAHSP form: a 15,000 K blackbody times
:math:`1 - e^{-\tau (\lambda / \lambda_{\rm edge})^3}`, zero redward of the edge
before broadening. The normalization (``balmer_norm``, ``spectral_balmer_norm``,
``Balmer_norm``) is the flux density at the edge before broadening. The edge is at
the vacuum Balmer limit, :math:`\lambda_{\rm edge} = 3647.05` Å. The edge is
convolved exactly with a Gaussian of velocity sigma ``balmer_vel`` (not a FWHM),
plus the instrumental resolution, on a fixed ln(λ) grid by FFT.

**High-order Balmer series.** The broad-line region also emits the Balmer lines
above the last tabulated broad Balmer line, up to the limit. They are too blended
to fit one by one, but together they fill 3650–4000 Å and join the continuum at
the edge (the "small blue bump"):

* The line fluxes are case-B ratios (Storey & Hummer 1995, :math:`T = 10^4` K:
  H-epsilon 0.159, H8 0.105, H9 0.0731, H10 0.0530, then :math:`\propto n^{-3}`)
  at the vacuum wavelengths
  :math:`\lambda_n = 1 / [R_{\rm H} (1/4 - 1/n^2)]`,
  :math:`R_{\rm H} = 109677.58` cm\ :sup:`−1`, times one scale factor.
* The series runs to :math:`n = 50`, 6 Å from the limit. The higher lines would
  add 1% of the H-beta flux inside those last 6 Å, where the broadened continuum
  edge already describes the merged emission. Every series line lies redward of
  the limit and the continuum is zero redward of it before broadening, so the two
  never describe the same emission.
* Only broad-line emission is modeled. The narrow high-order Balmer lines and the
  nebular Balmer continuum come from the host nebular emission (see :doc:`host`).
* The series starts one level above the highest broad Balmer line of the line
  table, and never below H-delta. The default spectral table ends with broad
  H-delta (``Hd_br``), so the spectral series starts at H-epsilon (:math:`n = 7`).
  The native photometric table (identical to GRAHSP) ends with H-gamma, so the
  photometric series starts at H-delta (:math:`n = 6`). No transition is counted
  twice, also when a joint fit extrapolates the native H-beta and H-gamma to bands
  outside the spectrum.

The series amplitude follows one rule with two anchors:

* **Broad H-beta in the fit.** Each series line has the fitted broad H-beta
  profile (the same Gaussian components, widths and velocity offsets) and the
  case-B flux ratio to the broad H-beta flux.
* **No broad H-beta** (for example an optical spectrum at :math:`z \gtrsim 1`, or
  a fit without lines). The series is tied to the Balmer continuum. The case-B
  series has a flat pseudo-continuum just redward of the limit,
  :math:`1.82 \times 10^{-3}` Å\ :sup:`−1` times the H-beta flux, and setting it
  equal to the unbroadened continuum at the edge gives the H-beta-equivalent
  flux. The line profile is one Gaussian with the Balmer-continuum velocity
  sigma.

In both cases the scale factor (``spectral_balmer_series_scale`` in jaxsedfit,
``Balmer_series_scale`` in the standalone model) has a log-normal prior with
median 1 and a width of a factor of 3. When neither H-beta nor the Balmer edge is
in the spectrum, the series and continuum are set by their priors only and, at
those wavelengths, contribute nothing to the spectral pixels. In photometry-only
fits the factor is fixed: the native table has H-gamma/H-beta = 0.25, which is
0.53 times case B, and the series continues that decrement with the case-B ratios
to H-gamma.

The series is part of the Balmer component (``balmer_rest_sed``,
``spectral_balmer_model``, ``f_bc_model``). ``spectral_balmer_series_model`` and
``f_balmer_series_model`` hold the series on its own.

Custom components
-----------------

A custom continuum or line component is defined once with
:class:`jaxsedfit.SpectralComponentSpec` and used by both joint fits and
standalone ``jaxqsofit`` fits:

.. code-block:: python

   import numpyro.distributions as dist
   from jaxsedfit import SpectralComponentSpec

   component = SpectralComponentSpec(
       name="extra_continuum",
       kind="continuum",  # or "broad_line" / "narrow_line"
       parameter_priors={"amplitude": dist.HalfNormal(1.0)},
       evaluate=my_component,
   )
   cfg.agn.components = [component]

The evaluator must be JAX-compatible and return the observed flux density in mJy
on the wavelength grid it receives. The helpers ``make_custom_component`` and
``make_custom_line_component`` build the same kind of component for
``cfg.agn.custom_components``:

.. code-block:: python

   import jax.numpy as jnp
   import numpyro.distributions as dist
   from jaxsedfit import make_custom_component


   def extra_continuum(wave, params, metadata):
       return params["amplitude"] * (wave / metadata["pivot"]) ** params["slope"]


   component = make_custom_component(
       "extra_continuum",
       {
           "amplitude": dist.LogNormal(jnp.log(0.1), 0.5),
           "slope": dist.Normal(0.0, 1.0),
       },
       extra_continuum,
       metadata={"pivot": 5100.0},
       frame="rest",  # or "observed"
   )
   cfg.agn.custom_components = (component,)

The parameters are sampled once, and the same realization is rendered on the
spectral pixels, on each filter's wavelength grid, and on the posterior SED grid.
Use ``make_custom_line_component(..., line_kind="broad" | "narrow")`` for an
additive line profile; narrow custom lines get the same host-aperture capture as
the built-in narrow lines.

**Broad absorption lines.** A custom component with
``metadata["component_type"] == "bal_absorption"`` returns an optical depth and is
applied as partial-covering multiplicative absorption, not additive flux. It
attenuates the AGN disk, additive AGN custom continua, Fe II, the Balmer continuum
and the broad lines consistently in the spectrum, the photometry and the rendered
SED; host, torus and narrow-line emission are not attenuated. In spectrum plots,
BAL curves are negative and show the removed flux.

.. warning::

   Posterior bundles made before the multiplicative joint-BAL correction encoded
   the BAL optical depth as positive additive flux. They still load but are
   scientifically invalid and must be refitted; this includes all
   ``aug31_def_bal`` bundles.
