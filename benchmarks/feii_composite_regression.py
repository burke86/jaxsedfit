"""Check that the default Fe II composite gives the same model on two checkouts.

The K-component Fe II basis must leave fits with the default ``jaxqsofit``
composite unchanged. This script records, for a photometry-only, a joint
(photometry + spectrum) and a spectrum-only setup that all use the default
composite, the NumPyro log density and every sample and deterministic site at
seeded prior draws. It records the same for the standalone spectral model
(``qso_fsps_joint_model``, the model behind jaxqsofit) with the composite's
UV and optical pieces, plus that model's posterior reconstruction of the
three draws. Run ``record`` once per checkout and then ``compare``::

    PYTHONPATH=<base>/src python benchmarks/feii_composite_regression.py record --out base.npz
    PYTHONPATH=<branch>/src python benchmarks/feii_composite_regression.py record --out branch.npz
    python benchmarks/feii_composite_regression.py compare base.npz branch.npz

``compare`` requires the same site names in both files and bit-identical
values. The setups use a small fake SSP library (as the unit tests do), so no
SSP file is needed and the run is light.
"""

from __future__ import annotations

import argparse
import sys

import jax
import numpy as np
import numpyro.distributions as dist
from numpyro.handlers import seed, substitute, trace
from numpyro.infer.util import log_density

jax.config.update("jax_enable_x64", True)

SEEDS = (0, 1, 2)
SETUPS = ("photometry", "joint", "spectrum")


class _FakeSSPData:
    ssp_lgmet = np.array([-2.0, -1.0, -0.3, 0.0])
    ssp_lg_age_gyr = np.array([-3.0, -2.0, -1.0, 0.0])
    ssp_wave = np.array([100.0, 500.0, 900.0, 2000.0, 5000.0, 10000.0])
    ssp_flux = np.ones((4, 4, 6))


def _patch_ssp() -> None:
    import jaxsedfit.context.ssp as preload

    preload._load_ssp_templates = lambda fn: _FakeSSPData()
    preload._SSP_DATA_CACHE.clear()
    preload._HOST_BASIS_CACHE.clear()


def build_config(setup: str, feii_template=None):
    """Small fit configuration for one setup, with the default Fe II composite.

    Parameters
    ----------
    setup : str
        ``"photometry"``, ``"joint"`` or ``"spectrum"``.
    feii_template : FeIITemplate or None
        Fe II template; None keeps the default composite.
    """
    from jaxsedfit.config import (
        AGNConfig,
        FeIITemplate,
        FilterCurve,
        FilterSet,
        FitConfig,
        GalaxyConfig,
        InferenceConfig,
        LikelihoodConfig,
        NebularConfig,
        Observation,
        PhotometryData,
        PriorConfig,
        SpectroscopyData,
    )

    with_photometry = setup in ("photometry", "joint")
    with_spectrum = setup in ("joint", "spectrum")
    spec_wave = np.linspace(2600.0, 7000.0, 160)
    return FitConfig(
        observation=Observation(object_id=f"feii-{setup}", redshift=0.05),
        photometry=(
            PhotometryData(filter_names=["f1", "f2"], fluxes=[1.0, 2.0], errors=[0.1, 0.2])
            if with_photometry
            else None
        ),
        filters=FilterSet(
            curves=[
                FilterCurve(name="f1", wave=[2200.0, 2800.0, 3400.0], transmission=[0.0, 1.0, 0.0]),
                FilterCurve(name="f2", wave=[4400.0, 5000.0, 5600.0], transmission=[0.0, 1.0, 0.0]),
            ]
            if with_photometry
            else []
        ),
        galaxy=GalaxyConfig(
            fit_host=True,
            dsps_ssp_fn="fake-feii-regression.h5",
            rest_wave_min=100.0,
            rest_wave_max=3.0e6,
            n_wave=512,
            sfh_n_steps=16,
            use_energy_balance=True,
            dust_alpha=2.0,
        ),
        agn=AGNConfig(
            fit_agn=True,
            fit_feii=True,
            fit_feii_broadening=True,
            fit_balmer_continuum=True,
            fit_lines=False,
            use_smart_line_priors=False,
            feii_template=FeIITemplate() if feii_template is None else feii_template,
        ),
        likelihood=LikelihoodConfig(variability_uncertainty=False, use_host_capture_model=False),
        spectroscopy=(
            SpectroscopyData(
                wave_obs=spec_wave,
                fluxes=np.ones_like(spec_wave),
                errors=np.full_like(spec_wave, 0.1),
            )
            if with_spectrum
            else None
        ),
        nebular=NebularConfig(enabled=True, f_esc=0.0, f_dust=0.2, zgas=0.02, lines_width=300.0),
        inference=InferenceConfig(map_steps=2),
        prior_config=PriorConfig(stellar_mass=dist.Normal(8.0, 1.0e-6)),
    )


def build_context(setup: str, feii_template=None):
    """Model context for one setup (fake SSP library)."""
    from jaxsedfit.context.build import build_model_context

    _patch_ssp()
    return build_model_context(build_config(setup, feii_template))


def evaluate(context, rng_seed: int) -> dict[str, np.ndarray]:
    """Log density, sample sites and deterministic sites at one seeded prior draw.

    Parameters
    ----------
    context : ModelContext
        Model context.
    rng_seed : int
        Seed of the prior draw.

    Returns
    -------
    dict[str, numpy.ndarray]
        ``log_density`` plus ``sample:<site>`` and ``deterministic:<site>`` arrays.
    """
    from jaxsedfit.model.sed import grahsp_photometric_model

    return evaluate_model(lambda: grahsp_photometric_model(context, include_components=True), rng_seed)


def composite_pieces():
    """UV and optical pieces of the default composite, split at FEII_UV_OPTICAL_SPLIT_A."""
    from jaxsedfit.context.templates import _load_vendored_feii_template
    from jaxsedfit.spectral.model import FEII_UV_OPTICAL_SPLIT_A

    wave, flux = _load_vendored_feii_template()
    uv = wave < FEII_UV_OPTICAL_SPLIT_A
    return wave[uv], flux[uv], wave[~uv], flux[~uv]


def standalone_model(fe_kwargs=None):
    """Standalone spectral model on a synthetic AGN spectrum (no host, no lines).

    Parameters
    ----------
    fe_kwargs : dict or None
        Fe II template keyword arguments; None uses the composite's UV and
        optical pieces.
    """
    from jaxsedfit.spectral.model import FSPSTemplateGrid, qso_fsps_joint_model

    wave = np.geomspace(2500.0, 6500.0, 400)
    flux = 10.0 * (wave / 4000.0) ** -1.5
    err = np.full(wave.size, 0.3)
    grid = FSPSTemplateGrid(
        wave=wave, templates=np.zeros((wave.size, 1)), template_meta=[{}],
        age_grid_gyr=np.ones(1), logzsol_grid=np.zeros(1),
    )
    if fe_kwargs is None:
        uv_wave, uv_flux, op_wave, op_flux = composite_pieces()
        fe_kwargs = dict(fe_uv_wave=uv_wave, fe_uv_flux=uv_flux, fe_op_wave=op_wave, fe_op_flux=op_flux)

    def model():
        return qso_fsps_joint_model(
            wave, flux, err, {}, {"n_lines": 0, "n_fgroups": 0}, grid,
            use_lines=False, prior_config={"PL_pivot": 4000.0}, decompose_host=False,
            fit_fe=True, fit_bc=True, **fe_kwargs,
        )

    return wave, model


def evaluate_model(model, rng_seed: int) -> dict[str, np.ndarray]:
    """Log density and all sites of a plain NumPyro model at one seeded prior draw."""
    prior_trace = trace(seed(model, rng_seed)).get_trace()
    params = {
        name: site["value"]
        for name, site in prior_trace.items()
        if site["type"] == "sample" and not site["is_observed"]
    }
    logp, _ = log_density(model, (), {}, params)
    det_trace = trace(seed(substitute(model, data=params), 0)).get_trace()
    out = {"log_density": np.asarray(logp)}
    for name, value in params.items():
        out[f"sample:{name}"] = np.asarray(value)
    for name, site in det_trace.items():
        if site["type"] == "deterministic":
            out[f"deterministic:{name}"] = np.asarray(site["value"])
    return out


def record_standalone(arrays: dict) -> None:
    from jaxsedfit.spectral.model import reconstruct_posterior_components

    wave, model = standalone_model()
    draws = []
    for rng_seed in SEEDS:
        values = evaluate_model(model, rng_seed)
        draws.append(values)
        for key, value in values.items():
            arrays[f"standalone|{rng_seed}|{key}"] = value
    samples = {
        key.split(":", 1)[1]: np.stack([values[key] for values in draws])
        for key in draws[0]
        if key.startswith(("sample:", "deterministic:"))
        and np.ndim(draws[0][key]) == 0
    }
    uv_wave, uv_flux, op_wave, op_flux = composite_pieces()
    recon = reconstruct_posterior_components(
        wave_out=wave, samples=samples, pred_out=None, age_grid_gyr=(1.0,), logzsol_grid=(0.0,),
        dsps_ssp_fn="unused.h5", prior_config={"PL_pivot": 4000.0}, fit_poly=False, fit_poly_order=0,
        fit_reddening=False, fe_uv_wave=uv_wave, fe_uv_flux=uv_flux, fe_op_wave=op_wave, fe_op_flux=op_flux,
        decompose_host=False,
    )
    for name, value in recon["draws"].items():
        if isinstance(value, dict):
            for sub_name, sub_value in value.items():
                arrays[f"standalone|recon|{name}:{sub_name}"] = np.asarray(sub_value)
        else:
            arrays[f"standalone|recon|{name}"] = np.asarray(value)
    print(f"standalone: recorded {len(SEEDS)} draws and their reconstruction")


def record(path: str) -> None:
    arrays = {}
    for setup in SETUPS:
        context = build_context(setup)
        for rng_seed in SEEDS:
            for key, value in evaluate(context, rng_seed).items():
                arrays[f"{setup}|{rng_seed}|{key}"] = value
        print(f"{setup}: recorded {len(SEEDS)} draws")
    record_standalone(arrays)
    np.savez(path, **arrays)
    print(f"wrote {path} ({len(arrays)} arrays)")


def compare(path_a: str, path_b: str) -> int:
    a, b = np.load(path_a), np.load(path_b)
    keys_a, keys_b = set(a.files), set(b.files)
    status = 0
    if keys_a != keys_b:
        print("Site sets differ.")
        print("  only in first:", sorted(keys_a - keys_b)[:20])
        print("  only in second:", sorted(keys_b - keys_a)[:20])
        status = 1
    n_diff = 0
    for key in sorted(keys_a & keys_b):
        va, vb = a[key], b[key]
        same = va.shape == vb.shape and va.dtype == vb.dtype and np.array_equal(va, vb, equal_nan=True)
        if not same:
            n_diff += 1
            if va.shape == vb.shape and va.size:
                max_diff = float(np.nanmax(np.abs(va.astype(float) - vb.astype(float))))
                print(f"DIFF {key}: max |a - b| = {max_diff:.3e}")
            else:
                print(f"DIFF {key}: shape {va.shape} vs {vb.shape}")
    for setup in (*SETUPS, "standalone"):
        for rng_seed in SEEDS:
            key = f"{setup}|{rng_seed}|log_density"
            if key in keys_a and key in keys_b:
                print(f"{setup} seed {rng_seed}: log density {float(a[key]):.17g} vs {float(b[key]):.17g}")
    n_common = len(keys_a & keys_b)
    print(f"{n_common} common arrays, {n_diff} differ")
    return 1 if (status or n_diff) else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--out", required=True)
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("first")
    cmp_.add_argument("second")
    args = parser.parse_args(argv)
    if args.command == "record":
        record(args.out)
        return 0
    return compare(args.first, args.second)


if __name__ == "__main__":
    sys.exit(main())
