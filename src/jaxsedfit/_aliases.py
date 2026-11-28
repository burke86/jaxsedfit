"""Import paths of the former flat module layout.

Before the package was split into subpackages, every module lived at the top
level (``jaxsedfit.spectral_model``, ``jaxsedfit.core``, ...). Downstream code
imports and patches those paths, and some of it checks module identity, so each
old path resolves to the moved module object itself rather than to a copy:
``jaxsedfit.spectral_model is jaxsedfit.spectral.model``.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys

MOVED_MODULES = {
    "jaxsedfit.approximate": "jaxsedfit.fitting.approximate",
    "jaxsedfit.batched": "jaxsedfit.fitting.batched",
    "jaxsedfit.benchmark": "jaxsedfit.validation.chimera",
    "jaxsedfit.calibration": "jaxsedfit.fitting.calibration",
    "jaxsedfit.core": "jaxsedfit.fitting.core",
    "jaxsedfit.filters": "jaxsedfit.data.filters",
    "jaxsedfit.host": "jaxsedfit.model.host",
    "jaxsedfit.inference": "jaxsedfit.fitting.inference",
    "jaxsedfit.mplstyle": "jaxsedfit.plotting.style",
    "jaxsedfit.preload": "jaxsedfit.context",
    "jaxsedfit.results": "jaxsedfit.fitting.results",
    "jaxsedfit.run": "jaxsedfit.cli",
    "jaxsedfit.spectral_components": "jaxsedfit.spectral.components",
    "jaxsedfit.spectral_config": "jaxsedfit.spectral.config",
    "jaxsedfit.spectral_contract": "jaxsedfit.spectral.contract",
    "jaxsedfit.spectral_custom_components": "jaxsedfit.spectral.custom_components",
    "jaxsedfit.spectral_defaults": "jaxsedfit.spectral.defaults",
    "jaxsedfit.spectral_geometry": "jaxsedfit.spectral.geometry",
    "jaxsedfit.spectral_model": "jaxsedfit.spectral.model",
    "jaxsedfit.spectral_plotting": "jaxsedfit.plotting.spectral",
    "jaxsedfit.spectral_reparameterization": "jaxsedfit.spectral.reparameterization",
    "jaxsedfit.spectral_results": "jaxsedfit.spectral.results",
    "jaxsedfit.spectroscopy": "jaxsedfit.spectral.api",
    "jaxsedfit.velocity": "jaxsedfit.spectral.velocity",
    "jaxsedfit.vizier": "jaxsedfit.data.vizier",
}


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str):
        self.target = target

    def create_module(self, spec):
        module = importlib.import_module(self.target)
        self._real_spec = module.__spec__
        return module

    def exec_module(self, module):
        # The import system stamps the alias spec onto the module; restore the real one.
        module.__spec__ = self._real_spec
        module.__loader__ = self._real_spec.loader


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        new = MOVED_MODULES.get(fullname)
        if new is None:
            return None
        return importlib.machinery.ModuleSpec(fullname, _AliasLoader(new))


def install() -> None:
    if not any(isinstance(finder, _AliasFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _AliasFinder())
