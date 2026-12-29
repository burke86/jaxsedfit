from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import jaxsedfit
from jaxsedfit.config import (
    FilterCurve,
    FilterSet,
    FitConfig,
    GalaxyConfig,
    Observation,
    PhotometryData,
    serialize_config,
)
from jaxsedfit.fitting.core import JAXSEDFit
from jaxsedfit.fitting.results import FitResult, PredictionResult
from jaxsedfit.spectral.defaults import build_default_bal_components


@pytest.fixture(autouse=True)
def _stub_active_model_sites(monkeypatch):
    names = {
        "s_mean",
        "joint_reduced_chi2",
        "log_spectrum_scale",
        "log_stellar_mass",
        "sed_reduced_chi2",
        "spectroscopy_reduced_chi2",
    }
    monkeypatch.setattr(
        "jaxsedfit.fitting.core._trace_latent_values",
        lambda model, seed: {name: np.array(0.0) for name in names},
    )


def _minimal_config() -> FitConfig:
    return FitConfig(
        observation=Observation(object_id="roundtrip", redshift=0.2),
        photometry=PhotometryData(filter_names=["toy"], fluxes=[1.0], errors=[0.1]),
        filters=FilterSet(
            curves=[
                FilterCurve(
                    name="toy",
                    wave=[1000.0, 2000.0, 3000.0],
                    transmission=[0.0, 1.0, 0.0],
                )
            ]
        ),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake.h5", n_wave=32, sfh_n_steps=8),
    )


def test_serialize_config_uses_custom_component_state_when_nested():
    config = _minimal_config()
    config.agn.custom_components = build_default_bal_components(
        np.array([1.0, 2.0, 3.0])
    )

    serialized = serialize_config(config)
    component = serialized["agn"]["custom_components"][0]

    assert component["__custom_component__"] is True
    assert component["name"] == "bal_nv"
    assert component["evaluate_ref"] == (
        "jaxsedfit.spectral.model:gaussian_bal_optical_depth_component"
    )
    assert "evaluate" not in component


def test_bal_custom_components_roundtrip_in_posterior_bundle(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "jaxsedfit.fitting.core.build_model_context",
        lambda config: SimpleNamespace(mw_ebv=0.03),
    )
    config = _minimal_config()
    config.agn.custom_components = build_default_bal_components(
        np.array([1.0, 2.0, 3.0])
    )
    fitter = JAXSEDFit(config)
    fitter.samples = {"log_stellar_mass": np.array([10.0, 10.2])}

    saved_path = fitter.save(tmp_path)
    loaded = JAXSEDFit.load(saved_path)

    assert [
        component.name for component in loaded.config.agn.custom_components
    ] == ["bal_nv", "bal_siiv", "bal_civ"]
    assert all(
        callable(component.evaluate)
        for component in loaded.config.agn.custom_components
    )
    assert loaded.config.agn.custom_components[0].evaluate.__name__ == (
        "gaussian_bal_optical_depth_component"
    )


def test_prediction_result_labels_line_components_and_groups():
    metadata = {
        "names": ["Hb_br_1", "Hb_br_2", "OIII_5007_1"],
        "line_lambda": np.array([4862.68, 4862.68, 5008.24]),
        "broad_mask": np.array([1.0, 1.0, 0.0]),
    }
    fitter = SimpleNamespace(
        config=SimpleNamespace(observation=SimpleNamespace(redshift=0.2)),
        spectral_line_metadata=lambda: metadata,
        context=SimpleNamespace(
            spec_wave_obs=np.array([5000.0, 5001.0, 7000.0, 7001.0]),
            spec_spectrum_index=np.array([0, 0, 1, 1]),
            spec_fluxes=np.array([1.1, 1.2, 2.1, 2.2]),
            spec_errors=np.full(4, 0.1),
            spec_mask=np.array([True, True, True, False]),
            spec_instruments=("SDSS", "DESI"),
        ),
    )
    amplitudes = np.array([[1.0, 2.0, 3.0], [1.5, 2.5, 3.5]])
    centers = np.log(metadata["line_lambda"])[None, :] + np.array(
        [[0.0, 1.0e-3, 0.0], [2.0e-4, 1.2e-3, -1.0e-4]]
    )
    predictive = PredictionResult(
        {
            "spectral_line_amp_per_component": amplitudes,
            "spectral_line_mu_per_component": centers,
            "spectral_line_sig_per_component": np.full((2, 3), 0.01),
            "redshift_fit": np.array([0.2, 0.2]),
            "spec_wave_obs": np.broadcast_to(
                np.array([5000.0, 5001.0, 7000.0, 7001.0]), (2, 4)
            ),
            "spec_spectrum_index": np.broadcast_to(
                np.array([0, 0, 1, 1]), (2, 4)
            ),
            "pred_spectrum_fluxes": np.array(
                [[1.0, 1.1, 2.0, 2.1], [1.2, 1.3, 2.2, 2.3]]
            ),
            "spec_continuum_model_fluxes": np.ones((2, 4)),
            "spectral_line_model": np.full((2, 4), 0.1),
            "spectral_feii_model": np.full((2, 4), 0.2),
            "spectral_balmer_model": np.full((2, 4), 0.3),
            "spectrum_scale_fit": np.array([[1.0, 2.0], [1.5, 2.5]]),
        },
        fitter=fitter,
    )

    assert tuple(predictive.spectrum.lines) == ("Hb_br_1", "Hb_br_2", "OIII_5007")
    np.testing.assert_allclose(
        predictive.spectrum.lines["Hb_br_1"].amplitude_mjy, amplitudes[:, 0]
    )
    np.testing.assert_allclose(
        predictive.spectrum.lines["Hb_br_2"].amplitude_mjy, amplitudes[:, 1]
    )
    assert predictive.spectrum.lines["Hb_br_2"].component_index == 2
    assert predictive.spectrum.lines["OIII_5007"].kind == "narrow"
    assert predictive.spectrum.line_groups["Hb_br"].component_names == (
        "Hb_br_1",
        "Hb_br_2",
    )
    np.testing.assert_allclose(
        predictive.spectrum.line_groups["Hb_br"].total_flux_w_m2,
        predictive.spectrum.lines["Hb_br_1"].flux_w_m2
        + predictive.spectrum.lines["Hb_br_2"].flux_w_m2,
    )
    hb1 = predictive.spectrum.lines["Hb_br_1"]
    np.testing.assert_allclose(hb1.amplitude_mjy, amplitudes[:, 0])
    assert tuple(obs.instrument for obs in predictive.spectrum.observations) == (
        "SDSS",
        "DESI",
    )
    np.testing.assert_allclose(
        predictive.spectrum.observations[1].continuum_flux_mjy,
        [[2.0, 2.0], [2.5, 2.5]],
    )
    np.testing.assert_allclose(
        predictive.spectrum.observations[0].residual_mjy,
        [[0.1, 0.1], [-0.1, -0.1]],
    )


def test_load_from_samples_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setattr("jaxsedfit.fitting.core.build_model_context", lambda config: SimpleNamespace(mw_ebv=0.03))
    fitter = JAXSEDFit(_minimal_config())
    fitter.samples = {
        "log_stellar_mass": np.array([10.0, 10.2, 10.4]),
        "sed_reduced_chi2": np.array([0.9, 1.0, 1.1]),
        "spectroscopy_reduced_chi2": np.array([1.1, 1.2, 1.3]),
        "joint_reduced_chi2": np.array([1.0, 1.1, 1.2]),
    }
    fitter.predictive = {"pred_fluxes": np.array([[0.9], [1.0], [1.1]])}
    monkeypatch.setattr(
        fitter,
        "predict",
        lambda *args, **kwargs: pytest.fail("save must not evaluate predictions"),
    )

    saved_path = fitter.save(tmp_path)
    assert saved_path.name == "roundtrip_samples.h5"
    with h5py.File(saved_path, "r") as h5f:
        assert h5f.attrs["posterior_bundle_format"] == "jaxsedfit_samples_meta_v2"
        assert h5f.attrs["aperture_model"] == "gaussian_psf_compact_narrow_v1"
        assert "log_stellar_mass" in h5f["samples"]
        assert "predictive" not in h5f
        assert "summary" not in h5f
    loaded = JAXSEDFit.load(saved_path)

    assert loaded.config.observation.object_id == "roundtrip"
    assert loaded.config.observation.redshift == 0.2
    assert loaded._loaded_posterior_path == saved_path
    np.testing.assert_allclose(loaded.samples["log_stellar_mass"], [10.0, 10.2, 10.4])
    np.testing.assert_allclose(loaded.samples["sed_reduced_chi2"], [0.9, 1.0, 1.1])
    np.testing.assert_allclose(
        loaded.samples["spectroscopy_reduced_chi2"],
        [1.1, 1.2, 1.3],
    )
    np.testing.assert_allclose(
        loaded.samples["joint_reduced_chi2"],
        [1.0, 1.1, 1.2],
    )
    assert loaded.predictive is None


def test_nuts_geometry_diagnostics_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "jaxsedfit.fitting.core.build_model_context",
        lambda config: SimpleNamespace(mw_ebv=0.03),
    )
    fitter = JAXSEDFit(_minimal_config())
    fitter.samples = {
        "log_stellar_mass": np.array([10.0, 10.2]),
        "log_spectrum_scale": np.array([-0.1, 0.1]),
    }
    fitter.predictive = {"pred_fluxes": np.array([[0.9], [1.1]])}
    fitter.nuts_result = {
        "mass_matrix_structure": [("log_stellar_mass", "redshift")],
        "max_tree_depth": (10, 8),
        "reparameterized_sites": {
            "log_spectrum_scale": "log_spectrum_continuum_pivot",
            "fcov": "fcov_prior_std",
        },
        "transition_diagnostics": {
            "n_transitions": 2,
            "n_divergent": 0,
            "final_tree_level_fraction": 0.5,
            "full_trajectory_fraction": 0.0,
            "bfmi": np.array([0.91]),
            "extra_fields": {"num_steps": np.array([[7, 128]])},
        },
        "metric_diagnostics": {
            "adapted_step_size": np.array(0.015),
            "blocks": [
                {
                    "sites": ("log_stellar_mass", "redshift"),
                    "dimension": 2,
                    "condition_number": 12.0,
                }
            ],
        },
    }

    saved_path = fitter.save(tmp_path)
    with h5py.File(saved_path, "r") as h5f:
        assert "nuts_diagnostics" in h5f

    loaded = JAXSEDFit.load(saved_path)
    diagnostics = loaded.nuts_result
    assert diagnostics["max_tree_depth"] == (10, 8)
    assert diagnostics["mass_matrix_structure"] == [
        ("log_stellar_mass", "redshift")
    ]
    assert diagnostics["reparameterized_sites"] == {
        "log_spectrum_scale": "log_spectrum_continuum_pivot",
        "fcov": "fcov_prior_std",
    }
    np.testing.assert_array_equal(
        diagnostics["transition_diagnostics"]["extra_fields"]["num_steps"],
        [[7, 128]],
    )
    np.testing.assert_allclose(
        diagnostics["metric_diagnostics"]["adapted_step_size"],
        0.015,
    )


def test_top_level_load_from_samples_accepts_unique_directory(monkeypatch, tmp_path):
    monkeypatch.setattr("jaxsedfit.fitting.core.build_model_context", lambda config: SimpleNamespace(mw_ebv=0.0))
    fitter = JAXSEDFit(_minimal_config())
    fitter.samples = {"log_stellar_mass": np.array([9.9])}
    fitter.predictive = {"pred_fluxes": np.array([[1.0]])}
    fitter.save(tmp_path)

    loaded = jaxsedfit.load(tmp_path)

    assert isinstance(loaded, JAXSEDFit)
    np.testing.assert_allclose(loaded.samples["log_stellar_mass"], [9.9])


def test_load_result_wraps_loaded_fitter(monkeypatch, tmp_path):
    monkeypatch.setattr("jaxsedfit.fitting.core.build_model_context", lambda config: SimpleNamespace(mw_ebv=0.0))
    fitter = JAXSEDFit(_minimal_config())
    fitter.samples = {"log_stellar_mass": np.array([9.8, 10.0])}
    fitter.predictive = {"pred_fluxes": np.array([[1.0], [1.2]])}
    saved_path = fitter.save(tmp_path)

    result = JAXSEDFit.load_result(saved_path)

    assert isinstance(result, FitResult)
    assert isinstance(result.fitter, JAXSEDFit)
    assert result.path == saved_path
    np.testing.assert_allclose(result.samples["log_stellar_mass"], [9.8, 10.0])
    assert np.isclose(result.median["log_stellar_mass"], 9.9)


def test_top_level_load_result(monkeypatch, tmp_path):
    monkeypatch.setattr("jaxsedfit.fitting.core.build_model_context", lambda config: SimpleNamespace(mw_ebv=0.0))
    fitter = JAXSEDFit(_minimal_config())
    fitter.samples = {"log_stellar_mass": np.array([9.8, 10.0])}
    fitter.predictive = {"pred_fluxes": np.array([[1.0], [1.2]])}
    saved_path = fitter.save(tmp_path)

    result = jaxsedfit.load_result(saved_path)

    assert isinstance(result, FitResult)
    assert result.path == saved_path


def test_fit_result_save_delegates_to_fitter(monkeypatch, tmp_path):
    monkeypatch.setattr("jaxsedfit.fitting.core.build_model_context", lambda config: SimpleNamespace(mw_ebv=0.0))
    fitter = JAXSEDFit(_minimal_config())
    fitter.samples = {"log_stellar_mass": np.array([9.8, 10.0])}
    fitter.predictive = {"pred_fluxes": np.array([[1.0], [1.2]])}
    result = fitter._make_result(method="map")

    saved_path = result.save(tmp_path)

    assert result.path == saved_path
    assert saved_path.exists()


def test_fit_result_save_uses_captured_state(monkeypatch, tmp_path):
    monkeypatch.setattr("jaxsedfit.fitting.core.build_model_context", lambda config: SimpleNamespace(mw_ebv=0.0))
    fitter = JAXSEDFit(_minimal_config())
    fitter.samples = {"log_stellar_mass": np.array([9.8, 10.0])}
    fitter.predictive = {"pred_fluxes": np.array([[1.0], [1.2]])}
    result = fitter._make_result(method="map")

    fitter._reset_fit_state()
    fitter.samples = {"log_stellar_mass": np.array([11.0])}
    fitter.predictive = {"pred_fluxes": np.array([[9.0]])}

    saved_path = result.save(tmp_path)

    with h5py.File(saved_path, "r") as h5f:
        np.testing.assert_allclose(h5f["samples"]["log_stellar_mass"][()], [9.8, 10.0])
        assert "predictive" not in h5f


def test_save_keeps_only_nuts_latent_samples(monkeypatch, tmp_path):
    monkeypatch.setattr("jaxsedfit.fitting.core.build_model_context", lambda config: SimpleNamespace(mw_ebv=0.0))
    fitter = JAXSEDFit(_minimal_config())
    fitter.samples = {
        "log_stellar_mass": np.array([9.8, 10.0]),
        "physical_scale": np.array([0.9, 1.1]),
        "pred_spectrum_fluxes": np.ones((2, 3840)),
    }
    fitter.nuts_result = {
        "mcmc": SimpleNamespace(
            last_state=SimpleNamespace(
                z={
                    "log_stellar_mass": np.array(10.0),
                    "scale_aux": np.array(1.0),
                }
            )
        ),
        "reparameterized_sites": {"physical_scale": "scale_aux"},
    }

    saved_path = fitter.save(tmp_path)

    with h5py.File(saved_path, "r") as h5f:
        assert set(h5f["samples"]) == {"log_stellar_mass", "physical_scale"}


def test_numeric_lists_use_compact_hdf5_datasets(monkeypatch, tmp_path):
    monkeypatch.setattr("jaxsedfit.fitting.core.build_model_context", lambda config: SimpleNamespace(mw_ebv=0.0))
    fitter = JAXSEDFit(_minimal_config())
    fitter.samples = {"log_stellar_mass": np.array([9.8, 10.0])}

    saved_path = fitter.save(tmp_path)

    with h5py.File(saved_path, "r") as h5f:
        compact_sequences = []
        h5f["config"].visititems(
            lambda name, node: compact_sequences.append(name)
            if isinstance(node, h5py.Dataset)
            and node.attrs.get("node_type") == "list_array"
            else None
        )
        # includes galaxy.ssfr_prior_range and the six likelihood.agn_variability_responsivity tuples
        assert len(compact_sequences) == 11
    loaded = JAXSEDFit.load(saved_path)
    assert loaded.config.photometry.fluxes == [1.0]
    assert [float(v) for v in loaded.config.galaxy.ssfr_prior_range] == [-14.0, -8.0]
    assert loaded.config.filters.curves[0].wave == [1000.0, 2000.0, 3000.0]


def test_load_from_samples_requires_unique_posterior_file(monkeypatch, tmp_path):
    monkeypatch.setattr("jaxsedfit.fitting.core.build_model_context", lambda config: SimpleNamespace(mw_ebv=0.0))
    (tmp_path / "a_samples.h5").write_bytes(b"")
    (tmp_path / "b_samples.h5").write_bytes(b"")

    with pytest.raises(FileNotFoundError, match="Multiple"):
        JAXSEDFit.load(tmp_path)


def test_old_sdss_posterior_without_width_preserves_stored_predictions(monkeypatch, tmp_path):
    monkeypatch.setattr("jaxsedfit.fitting.core.build_model_context", lambda config: SimpleNamespace(mw_ebv=0.03))
    cfg = _minimal_config()
    cfg.photometry.filter_names[0] = cfg.filters.curves[0].name = "g_sdss"
    cfg.photometry.time_averaged = [True] + [False] * (len(cfg.photometry.fluxes) - 1)
    fitter = JAXSEDFit(cfg)
    fitter.samples = {"log_stellar_mass": np.array([10.0, 10.2])}
    saved_path = fitter.save(tmp_path)
    stored = np.array([[1.1], [1.2]])
    with h5py.File(saved_path, "a") as h5f:
        h5f.create_group("predictive").create_dataset("pred_fluxes", data=stored)
    loaded = JAXSEDFit.load(saved_path)
    assert "s_mean" not in loaded.samples
    np.testing.assert_array_equal(loaded.predict()["pred_fluxes"], stored)
    with pytest.raises(ValueError, match="posterior lacks the time-averaged photometric width"):
        loaded.predict(max_draws=1)


def test_archive_fixed_diagnostics_regenerate_from_draws(monkeypatch, tmp_path):
    monkeypatch.setattr("jaxsedfit.fitting.core.build_model_context", lambda config: SimpleNamespace(mw_ebv=0.0))
    fitter = JAXSEDFit(_minimal_config())
    fitter.samples = {"log_stellar_mass": np.array([9.8, 10.0])}
    path = fitter.save(tmp_path)
    with h5py.File(path, "r+") as handle:
        cfg = fitter._read_hdf5_node(handle, "config")
        cfg["likelihood"]["reference_spectrum_floor"] = 0.08
        del handle["config"]
        fitter._write_hdf5_node(handle, "config", cfg)
        handle["samples"]["joint_chi2"] = np.ones(2)
        handle.require_group("predictive")["sed_reduced_chi2"] = np.ones(2)
    restored = JAXSEDFit.load(path)
    assert restored.predictive is None
    assert "joint_chi2" not in restored.samples
    np.testing.assert_array_equal(restored.samples["log_stellar_mass"], fitter.samples["log_stellar_mass"])


@pytest.mark.parametrize("flags", [None, [False, True], [True, False]])
def test_time_average_round_trip(monkeypatch, tmp_path, flags):
    monkeypatch.setattr("jaxsedfit.fitting.core.build_model_context", lambda config: SimpleNamespace(mw_ebv=0.0))
    cfg = _minimal_config()
    cfg.photometry = PhotometryData(["u_sdss", "W1"], [1., 2.], [0.1, 0.1], time_averaged=flags)
    fit = JAXSEDFit(cfg)
    fit.samples = {"log_stellar_mass": np.array([10.0, 10.2])}
    if flags:
        fit.samples["s_mean"] = np.array([0.03, 0.07])
    loaded = JAXSEDFit.load(fit.save(tmp_path))
    assert loaded.config.photometry.time_averaged == flags
    assert ("s_mean" in loaded.samples) == bool(flags)


@pytest.mark.parametrize("has_width, fixed", [(True, False), (True, True), (False, True), (False, False)])
def test_sdss_archive_without_temporal_metadata(monkeypatch, tmp_path, has_width, fixed):
    monkeypatch.setattr("jaxsedfit.fitting.core.build_model_context", lambda config: SimpleNamespace(mw_ebv=0.0))
    cfg = _minimal_config()
    cfg.photometry = PhotometryData(["g_sdss", "W1"], [1., 2.], [0.1, 0.1])
    fit = JAXSEDFit(cfg)
    fit.samples = {"log_stellar_mass": np.array([10., 10.2])}
    if has_width:
        fit.samples["s_mean"] = np.array([0.03, 0.07])
    path = fit.save(tmp_path)
    with h5py.File(path, "r+") as f:
        data = fit._read_hdf5_node(f, "config")
        del f.attrs["time_averaged_width"]
        if has_width:
            f.move("samples/s_mean", "samples/s_sdss")
        del data["photometry"]["time_averaged"]
        if fixed:
            data["likelihood"]["reference_photometry_floor"] = 0.1
        del f["config"]
        fit._write_hdf5_node(f, "config", data)
    loaded = JAXSEDFit.load(path)
    np.testing.assert_array_equal(loaded.samples["log_stellar_mass"], fit.samples["log_stellar_mass"])
    assert loaded.config.photometry.time_averaged == ([True, False] if fixed or has_width else None)
    if has_width:
        np.testing.assert_array_equal(loaded.samples["s_mean"], fit.samples["s_mean"])
    elif fixed:
        with pytest.raises(ValueError, match="posterior lacks the time-averaged photometric width"):
            loaded.predict(max_draws=1)


@pytest.mark.parametrize("flags, expected", [(None, [True, True, False]), ([True, False, True], [True, False, False])])
def test_legacy_width_preserves_original_scope_and_draws(monkeypatch, tmp_path, flags, expected):
    monkeypatch.setattr("jaxsedfit.fitting.core.build_model_context", lambda config: SimpleNamespace(mw_ebv=0.0))
    cfg = _minimal_config()
    cfg.photometry = PhotometryData(["g_sdss", "i_sdss", "W1"], [1.] * 3, [0.1] * 3, time_averaged=flags)
    fit = JAXSEDFit(cfg)
    widths = np.array([0.03, 0.07])
    fit.samples = {"log_stellar_mass": np.array([10., 10.2]), "s_mean": widths}
    path = fit.save(tmp_path)
    with h5py.File(path, "r+") as f:
        del f.attrs["time_averaged_width"]
        f.move("samples/s_mean", "samples/s_sdss")
        f.create_group("predictive")["s_sdss"] = widths
        fit._write_hdf5_node(f, "summary", {"s_sdss": {"median": 0.05}})
    loaded = JAXSEDFit.load(path)
    assert loaded.config.photometry.time_averaged == expected
    assert "s_sdss" not in loaded.samples
    np.testing.assert_array_equal(loaded.samples["s_mean"], widths)
    np.testing.assert_array_equal(loaded.predictive["s_mean"], widths)
    assert loaded._saved_summary["s_mean"]["median"] == 0.05
    with h5py.File(loaded.save(tmp_path / "resaved"), "r") as f:
        assert f.attrs["time_averaged_width"] == "s_mean"
        assert "s_sdss" not in f["samples"]
        np.testing.assert_array_equal(f["samples"]["s_mean"], widths)


@pytest.mark.parametrize("legacy", [True, False])
def test_marked_w1_archive_without_width(monkeypatch, tmp_path, legacy):
    monkeypatch.setattr("jaxsedfit.fitting.core.build_model_context", lambda config: SimpleNamespace(mw_ebv=0.0))
    cfg = _minimal_config()
    cfg.photometry = PhotometryData(["W1"], [1.], [0.1], time_averaged=[True])
    fit = JAXSEDFit(cfg)
    fit.samples = {"log_stellar_mass": np.array([10., 10.2])}
    path = fit.save(tmp_path)
    if legacy:
        with h5py.File(path, "r+") as f:
            del f.attrs["time_averaged_width"]
    loaded = JAXSEDFit.load(path)
    assert loaded.config.photometry.time_averaged_mask == (not legacy,)
    if not legacy:
        with pytest.raises(ValueError, match="posterior lacks.*s_mean"):
            loaded.predict(max_draws=1)


@pytest.mark.parametrize("legacy_fields", [False, True])
def test_archived_aperture_options_are_consumed_at_load(monkeypatch, tmp_path, legacy_fields):
    monkeypatch.setattr("jaxsedfit.fitting.core.build_model_context", lambda config: SimpleNamespace(mw_ebv=0.0))
    fitter = JAXSEDFit(_minimal_config())
    fitter.samples = {"log_stellar_mass": np.array([9.8, 10.0])}
    path = fitter.save(tmp_path)
    with h5py.File(path, "r+") as h5f:
        del h5f.attrs["aperture_model"]
        config = fitter._read_hdf5_node(h5f, "config")
        if legacy_fields:
            config["galaxy"]["psf_host_response"] = "circular"
            config["agn"]["narrow_line_spatial"] = "extended"
        del h5f["config"]
        fitter._write_hdf5_node(h5f, "config", config)
    with pytest.warns(UserWarning, match="predates the current Gaussian PSF"):
        restored = JAXSEDFit.load(path)
    np.testing.assert_array_equal(restored.samples["log_stellar_mass"], fitter.samples["log_stellar_mass"])
    assert not hasattr(restored.config.galaxy, "psf_host_response")
    assert not hasattr(restored.config.agn, "narrow_line_spatial")
    resaved = restored.save(tmp_path / "resaved")
    with h5py.File(resaved, "r") as h5f:
        assert h5f.attrs["aperture_model"] == "legacy_or_unspecified"
    with pytest.warns(UserWarning, match="predates the current Gaussian PSF"):
        JAXSEDFit.load(resaved)
