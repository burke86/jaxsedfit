API Reference
=============

These pages describe the technical API for ``jaxsedfit``. For a guided
introduction, start with the tutorials; this section is organized by interface
and module for reference work.

Primary Interface
-----------------

- :class:`jaxsedfit.JAXSEDFit`
- :class:`jaxsedfit.FitConfig`
- :class:`jaxsedfit.FitResult`
- :func:`jaxsedfit.fit_batch`
- :func:`jaxsedfit.load_from_samples`

Package Layout
--------------

- ``jaxsedfit`` (top level): the public API, ``config`` and ``simulation``.
- ``jaxsedfit.fitting``: the :class:`~jaxsedfit.JAXSEDFit` fitter (``core``), batched
  fits (``batched``), Gaussian approximations (``approximate``), ``inference``,
  ``calibration`` and ``results``.
- ``jaxsedfit.model``: the NumPyro SED model, one submodule per physical component.
- ``jaxsedfit.context``: per-object data, templates and caches (``ModelContext``).
- ``jaxsedfit.spectral``: the detailed spectral-fitting engine and its public ``api``.
- ``jaxsedfit.data``: the filter registry (``filters``) and VizieR queries (``vizier``).
- ``jaxsedfit.plotting``: SED (``sed``) and spectral (``spectral``) figures and the
  matplotlib ``style``.
- ``jaxsedfit.validation``: the Chimera benchmark (``chimera``).
- ``jaxsedfit.cli``: the ``jaxsedfit`` command.

The former flat module paths (``jaxsedfit.core``, ``jaxsedfit.preload``,
``jaxsedfit.spectral_model``, ...) still import, as the moved modules themselves.

API Sections
------------

.. toctree::
   :maxdepth: 2

   fitting
   simulation
   config
   model
   spectroscopy
   filters
   host
   preload
   plotting
