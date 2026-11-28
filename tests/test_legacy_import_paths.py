"""The flat module paths from before the package split keep working.

Downstream packages (jaxqsofit, qvc and analysis scripts) import and patch the
old paths, and jaxqsofit checks module identity, so an old path must resolve to
the moved module object itself.
"""

import importlib

import pytest

from jaxsedfit._aliases import MOVED_MODULES


@pytest.mark.parametrize("old, new", sorted(MOVED_MODULES.items()))
def test_old_module_path_is_the_moved_module(old, new):
    moved = importlib.import_module(new)
    assert importlib.import_module(old) is moved
    assert moved.__spec__.name == new


def test_patching_through_an_old_path_patches_the_moved_module(monkeypatch):
    import jaxsedfit.spectral_model as old
    import jaxsedfit.spectral.model as new

    monkeypatch.setattr(old, "_legacy_path_probe", 1, raising=False)
    assert new._legacy_path_probe == 1


@pytest.mark.parametrize("package", ["jaxsedfit.model", "jaxsedfit.context"])
def test_every_name_of_the_former_single_module_still_imports(package):
    module = importlib.import_module(package)
    for name in module._LEGACY_NAMES:
        assert getattr(module, name) is not None, name


def test_former_flat_module_names_resolve_to_their_definitions():
    from jaxsedfit.context.build import build_model_context as build
    from jaxsedfit.model import _powerlaw_jax, sed_numpyro_model
    from jaxsedfit.model.agn import _powerlaw_jax as powerlaw
    from jaxsedfit.model.sed import sed_numpyro_model as model
    from jaxsedfit.plotting import plot_fit_sed
    from jaxsedfit.plotting.sed import plot_fit_sed as plot
    from jaxsedfit.preload import build_model_context

    assert _powerlaw_jax is powerlaw
    assert sed_numpyro_model is model
    assert build_model_context is build
    assert plot_fit_sed is plot


def test_unknown_names_still_raise_attribute_error():
    import jaxsedfit.model

    with pytest.raises(AttributeError):
        jaxsedfit.model.not_a_model_name  # noqa: B018
