Model Package
=============

.. currentmodule:: jaxsedfit.model.sed

The SED model is the package :mod:`jaxsedfit.model`. Its entry points live in
:mod:`jaxsedfit.model.sed`, and the physics sits in one submodule per component:
``stellar``, ``sfh`` and ``metallicity`` (host stars), ``agn`` and
``agn_variability``, ``nebular``, ``dust``, ``line_profiles``, ``photometry``
(redshifting, IGM and filters), ``aperture``, ``joint_spectrum``, ``likelihood``,
``priors``, ``cosmology`` and ``constants``. ``from jaxsedfit.model import <name>``
still works for every name of the former single module.

Preferred Public Names
----------------------

.. autofunction:: sed_numpyro_model

.. autofunction:: evaluate_sed_model

.. autofunction:: photometric_log_likelihood

.. autofunction:: spectroscopic_log_likelihood

Compatibility Names
-------------------

.. autofunction:: grahsp_photometric_model

.. autofunction:: evaluate_photometric_state

.. autofunction:: jaxsedfit.model.likelihood.photometric_loglike

.. autofunction:: jaxsedfit.model.likelihood.spectroscopic_loglike
