Model Context
=============

:mod:`jaxsedfit.context` (formerly ``jaxsedfit.preload``, which remains an alias)
builds everything the model needs once per object: SSP and template libraries
(``ssp``, ``templates``, ``nebular``), filter projections (``bandpasses``, ``igm``),
spectral coverage (``spectral_data``) and the :class:`ModelContext` itself (``build``).

.. currentmodule:: jaxsedfit.context.build

.. autoclass:: ModelContext
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: jaxsedfit.context.bandpasses.LoadedFilter
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: jaxsedfit.context.templates.LoadedTemplates
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: jaxsedfit.context.ssp.SSPData
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: jaxsedfit.context.ssp.HostBasis
   :members:
   :undoc-members:
   :show-inheritance:

.. autofunction:: build_model_context

.. autofunction:: jaxsedfit.context.ssp.load_cached_ssp_data
