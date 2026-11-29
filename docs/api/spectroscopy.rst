Spectroscopy Engine
===================

.. currentmodule:: jaxsedfit.spectral.api

The functions on this page are the supported integration boundary for detailed
quasar spectral modeling. External fitters should use these names instead of
importing implementation helpers from the other :mod:`jaxsedfit.spectral` submodules.

.. autoclass:: SpectralComponentConfig
   :members:

.. autoclass:: SpectrumConfig
   :members:

.. autoclass:: SpectralComponentSpec
   :members:

.. autoclass:: LineDefinition
   :members:

.. autoclass:: SpectralSites
   :members:

.. autofunction:: build_spectral_prior_config

.. autofunction:: build_joint_tied_line_meta

.. autofunction:: evaluate_joint_spectral_components

.. autofunction:: render_joint_feature_state

.. autofunction:: line_complex_dense_mass_blocks

.. autofunction:: line_component_metadata

.. autofunction:: gaussian_flambda_flux_erg_s_cm2

.. autofunction:: gaussian_fnu_flux_w_m2

.. autofunction:: normal_lognormal_standardization_reparam

Balmer continuum and high-order Balmer series
---------------------------------------------

.. automodule:: jaxsedfit.balmer
   :members: balmer_continuum, balmer_continuum_unbroadened, render_balmer_series, continuum_tied_series_anchor, balmer_series_plan, balmer_series_first_level, balmer_wavelength_vacuum
