from pathlib import Path
import sys
import types

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pytest

from jaxsedfit.plotting.sed import (
    PLOT_COLORS,
    _COMPONENT_STYLE,
    _STANDARDIZED_RESIDUAL_LABEL,
    _bridged_jaxsedfit_agn_lines,
    _grouped_trace_samples,
    _median_effective_variance,
    _place_overlapping_band_annotations,
    plot_corner,
    plot_fit_sed,
    plot_trace,
)
from jaxsedfit.plotting.spectral import (
    _TOTAL_LINES_COLOR,
    _spectral_component_color,
    _spectral_component_linewidth,
)


def test_joint_line_bridge_rescales_native_jaxsedfit_shape():
    pred = {
        "line_bl_obs_sed": np.array([[1.0, 2.0, 1.0]]),
        "line_nl_obs_sed": np.array([[0.5, 0.5, 0.5]]),
        "line_fluxes": np.array([[1.0, 1.0]]),
        "feii_fluxes": np.zeros((1, 2)),
        "spectral_line_photometry": np.array([[2.0, 4.0]]),
    }

    bridged = _bridged_jaxsedfit_agn_lines(pred)

    np.testing.assert_allclose(bridged, 3.0 * np.array([[1.5, 2.5, 1.5]]))


def test_joint_line_bridge_prefers_rendered_spectral_sed():
    rendered = np.array([[0.1, 0.4, 0.2]])
    pred = {
        "spectral_line_obs_sed": rendered,
        "line_bl_obs_sed": np.array([[10.0, 20.0, 10.0]]),
        "line_fluxes": np.array([[1.0, 1.0]]),
        "spectral_line_photometry": np.array([[100.0, 100.0]]),
    }

    bridged = _bridged_jaxsedfit_agn_lines(pred)

    np.testing.assert_array_equal(bridged, rendered)


def test_component_style_separates_feii_from_agn_lines():
    styles = {label: keys for keys, label, *_ in _COMPONENT_STYLE}

    assert "feii_obs_sed" not in styles["AGN lines"]
    assert styles["Fe II"] == ("feii_obs_sed",)


def test_spectral_line_colors_are_stable_and_semantic():
    for index in range(12):
        assert _spectral_component_color("broad_lines", index) == "#97266d"
        assert _spectral_component_color("jaxsedfit_torus", index) == PLOT_COLORS["torus"]
        assert _spectral_component_color("narrow_lines", index) == PLOT_COLORS["nebular"]
    assert _spectral_component_color("bal_civ", 2) == "#D55E00"
    assert _TOTAL_LINES_COLOR == PLOT_COLORS["agn_lines"]
    assert _spectral_component_linewidth("bal_civ") == pytest.approx(1.8)
    assert _spectral_component_linewidth("broad_lines") == pytest.approx(1.4)


def test_plot_fit_sed_writes_output(tmp_path):
    class _Filter:
        def __init__(self, lam):
            self.effective_wavelength = lam

    class _Obs:
        object_id = "demo-object"

    class _Phot:
        fluxes = [1.0, 2.0, 1.5]
        errors = [0.1, 0.2, 0.15]
        filter_names = ["f1", "f2", "f3"]

    class _Cfg:
        observation = _Obs()
        photometry = _Phot()

    wave = np.array([1000.0, 2000.0, 4000.0, 8000.0])
    flux = np.array([0.8, 1.5, 1.8, 1.0])
    phot = np.array([0.9, 1.9, 1.4])

    class _Fitter:
        config = _Cfg()
        context = type(
            "_Context",
            (),
            {
                "filters": [_Filter(1200.0), _Filter(2500.0), _Filter(6000.0)],
                "spec_wave_obs": np.array([1800.0, 2200.0, 2600.0]),
                "spec_fluxes": np.array([1.2, 1.4, 1.3]),
                "spec_mask": np.array([True, False, True]),
                "spec_spectrum_index": np.array([0, 0, 0]),
            },
        )()

        def predict(self, posterior="latest"):
            return {
                "obs_wave": wave[None, :],
                "pred_fluxes": phot[None, :],
                "host_obs_sed": (0.5 * flux)[None, :],
                "dust_obs_sed": (0.12 * flux)[None, :],
                "disk_obs_sed": (0.2 * flux)[None, :],
                "torus_obs_sed": (0.1 * flux)[None, :],
                "feii_obs_sed": (0.05 * flux)[None, :],
                "line_obs_sed": (0.05 * flux)[None, :],
                "line_bl_obs_sed": (0.03 * flux)[None, :],
                "line_nl_obs_sed": (0.02 * flux)[None, :],
                "line_liner_obs_sed": np.zeros((1, flux.size)),
                "balmer_obs_sed": (0.03 * flux)[None, :],
                "agn_obs_sed": (0.4 * flux)[None, :],
                "total_obs_sed": flux[None, :],
                "spectrum_scale_fit": np.array([0.5]),
                "spec_wave_obs": np.array([[1800.0, 2200.0, 2600.0]]),
                "spectral_line_model_aperture": np.array([[0.2, 0.3, 0.4]]),
                "spectral_feii_model": np.array([[0.1, 0.1, 0.1]]),
                "spectral_feii_obs_sed": (0.06 * flux)[None, :],
                "spectral_balmer_obs_sed": (0.04 * flux)[None, :],
            }

    output = tmp_path / "sed_plot.png"
    fig = plot_fit_sed(_Fitter(), output_path=output)
    fitter = _Fitter()
    fitter.config.observation.redshift = 1.0
    for residual in (True, False):
        rest = plot_fit_sed(fitter, rest_frame=True, plot_residual=residual)
        assert rest.axes[-1].get_xlabel() == "Rest-frame wavelength (Å)"
        for observed_line, rest_line in zip(fig.axes[0].lines, rest.axes[0].lines):
            np.testing.assert_allclose(rest_line.get_xdata(), np.asarray(observed_line.get_xdata()) / 2)
            np.testing.assert_allclose(rest_line.get_ydata(), observed_line.get_ydata())
        for observed_collection, rest_collection in zip(fig.axes[0].collections, rest.axes[0].collections):
            if observed_collection.get_label() == "Model photometry":
                np.testing.assert_allclose(rest_collection.get_offsets()[:, 0], observed_collection.get_offsets()[:, 0] / 2)
            for observed_path, rest_path in zip(observed_collection.get_paths(), rest_collection.get_paths()):
                if observed_collection.get_label() != "Model photometry":
                    np.testing.assert_allclose(rest_path.vertices[:, 0], observed_path.vertices[:, 0] / 2)
        if residual:
            np.testing.assert_allclose(rest.axes[1].containers[0].lines[0].get_xdata(), np.array([600, 1250, 3000]))
        np.testing.assert_allclose(rest.axes[0].get_xlim(), np.asarray(fig.axes[0].get_xlim()) / 2)
    prediction = fitter.predict()
    prediction["redshift_fit"] = np.array([2.0, 4.0])
    fitter.predict = lambda **kwargs: prediction
    rest = plot_fit_sed(fitter, rest_frame=True, plot_residual=False)
    np.testing.assert_allclose(rest.axes[0].get_xlim(), np.asarray(fig.axes[0].get_xlim()) / 4)
    assert fig is not None
    spectrum_lines = [
        line
        for line in fig.axes[0].lines
        if line.get_label() == "Observed spectrum"
    ]
    assert len(spectrum_lines) == 1
    assert spectrum_lines[0].get_color() == PLOT_COLORS["data"]
    assert np.array_equal(spectrum_lines[0].get_xdata(), np.array([1800.0, 2600.0]))
    assert np.array_equal(spectrum_lines[0].get_ydata(), np.array([2.4, 2.6]))
    agn_line_curves = [line for line in fig.axes[0].lines if line.get_label() == "AGN lines"]
    assert len(agn_line_curves) == 1
    assert np.array_equal(agn_line_curves[0].get_xdata(), wave)
    assert len([line for line in fig.axes[0].lines if line.get_label() == "Fe II"]) == 1
    assert len([line for line in fig.axes[0].lines if line.get_label() == "Balmer cont."]) == 1
    assert [text.get_text() for text in fig.axes[0].texts[:3]] == ["f1", "f2", "f3"]
    for annotation in fig.axes[0].texts[:3]:
        assert annotation.get_zorder() == 20
        assert annotation.get_bbox_patch().get_alpha() == pytest.approx(0.62)
        assert annotation.get_rotation() == pytest.approx(90.0)
        assert annotation.get_rotation_mode() == "default"
    assert [annotation.get_position() for annotation in fig.axes[0].texts[:3]] == [
        (0, 8),
        (0, 8),
        (0, 8),
    ]
    FigureCanvasAgg(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for annotation in fig.axes[0].texts[:3]:
        point_y = fig.axes[0].transData.transform(annotation.xy)[1]
        assert annotation.get_window_extent(renderer).y0 > point_y
    assert output.exists()
    assert output.stat().st_size > 0


def test_colliding_band_annotations_follow_point_height():
    fig, ax = plt.subplots()
    annotations = [
        ax.annotate(
            label,
            point,
            xytext=(0, 8),
            textcoords="offset points",
            rotation=90,
        )
        for label, point in (
            ("near_lower", (0.5000, 0.3)),
            ("near_upper", (0.5001, 0.7)),
            ("far", (0.8, 0.5)),
        )
    ]

    _place_overlapping_band_annotations(fig, annotations)

    assert [annotation.get_position() for annotation in annotations] == [
        (0, -8),
        (0, 8),
        (0, 8),
    ]
    assert [annotation.get_verticalalignment() for annotation in annotations] == [
        "top",
        "bottom",
        "bottom",
    ]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    below_point_y = ax.transData.transform(annotations[0].xy)[1]
    assert annotations[0].get_window_extent(renderer).y1 < below_point_y
    plt.close(fig)


def test_plot_fit_sed_can_disable_band_annotations(tmp_path):
    class _Filter:
        def __init__(self, lam):
            self.effective_wavelength = lam

    class _Obs:
        object_id = "demo-object"

    class _Phot:
        fluxes = [1.0, 2.0, 1.5]
        errors = [0.1, 0.2, 0.15]
        filter_names = ["f1", "f2", "f3"]

    class _Cfg:
        observation = _Obs()
        photometry = _Phot()

    wave = np.array([1000.0, 2000.0, 4000.0, 8000.0])
    flux = np.array([0.8, 1.5, 1.8, 1.0])
    phot = np.array([0.9, 1.9, 1.4])

    class _Fitter:
        config = _Cfg()
        context = type("_Context", (), {"filters": [_Filter(1200.0), _Filter(2500.0), _Filter(6000.0)]})()

        def predict(self, posterior="latest"):
            return {
                "obs_wave": wave[None, :],
                "pred_fluxes": phot[None, :],
                "host_obs_sed": (0.5 * flux)[None, :],
                "agn_obs_sed": (0.4 * flux)[None, :],
                "total_obs_sed": flux[None, :],
            }

    output = tmp_path / "sed_plot_no_labels.png"
    fig = plot_fit_sed(_Fitter(), output_path=output, annotate_band_names=False)
    assert fig is not None
    assert output.exists()
    assert output.stat().st_size > 0


def test_plot_fit_sed_uses_likelihood_photometry_and_plotted_chi2():
    class _Filter:
        def __init__(self, wavelength):
            self.effective_wavelength = wavelength

    config = types.SimpleNamespace(
        observation=types.SimpleNamespace(object_id="dereddened"),
        photometry=types.SimpleNamespace(
            fluxes=[1.0, 1.0],
            errors=[0.1, 0.1],
            filter_names=["f1", "f2"],
        ),
    )
    context = types.SimpleNamespace(
        filters=[_Filter(2000.0), _Filter(4000.0)],
        fluxes=np.array([2.0, 4.0]),
        errors=np.array([0.2, 0.4]),
        upper_limits=np.array([False, False]),
    )
    prediction = {
        "obs_wave": np.array([[1000.0, 2000.0, 4000.0]]),
        "pred_fluxes": np.array([[1.5, 3.5], [1.7, 3.7]]),
        "total_obs_sed": np.array([[1.0, 2.0, 1.0]]),
        "sed_reduced_chi2": np.array([1.0, 3.0]),
    }
    fitter = types.SimpleNamespace(
        config=config,
        context=context,
        predict=lambda posterior="latest": prediction,
    )

    fig = plot_fit_sed(fitter)

    observed = next(
        container
        for container in fig.axes[0].containers
        if container.get_label() == "Observed photometry"
    )
    np.testing.assert_allclose(observed.lines[0].get_ydata(), context.fluxes)
    residual_points = fig.axes[1].containers[0].lines[0]
    np.testing.assert_allclose(residual_points.get_ydata(), [2.0, 1.0])
    assert fig.axes[1].get_ylabel() == _STANDARDIZED_RESIDUAL_LABEL
    chi2_labels = [
        text for text in fig.axes[1].texts if r"\chi^2/N" in text.get_text()
    ]
    assert len(chi2_labels) == 1
    assert chi2_labels[0].get_text() == r"$\chi^2/N = 2.50$"
    assert chi2_labels[0].get_color() == "black"

    # Exercise the public API as well as the single-panel layout.
    from jaxsedfit.fitting.core import JAXSEDFit

    single = JAXSEDFit.plot_sed(fitter, plot_residual=False)
    assert len(single.axes) == 1
    assert single.axes[0].get_xlabel() == "Observed-frame wavelength (Å)"
    assert single.axes[0].get_xscale() == "log"
    assert single.axes[0].get_yscale() == "log"
    np.testing.assert_allclose(single.axes[0].get_xlim(), fig.axes[0].get_xlim())
    assert not any(r"\chi^2/N" in text.get_text() for text in single.axes[0].texts)


def test_median_effective_variance_matches_nebular_and_lyman_terms():
    filters = [
        types.SimpleNamespace(effective_wavelength=1000.0),
        types.SimpleNamespace(effective_wavelength=2000.0),
    ]
    likelihood = types.SimpleNamespace(
        systematics_width=0.0,
        agn_systematics_width=0.0,
        variability_uncertainty=False,
        attenuation_model_uncertainty=False,
        lyman_break_uncertainty=True,
        local_nebular_line_uncertainty_dex=0.1,
    )
    fitter = types.SimpleNamespace(
        config=types.SimpleNamespace(
            likelihood=likelihood,
            photometry=types.SimpleNamespace(errors=[0.1, 0.1], fluxes=[1.0, 1.0]),
        ),
        context=types.SimpleNamespace(
            filters=filters,
            errors=np.array([0.1, 0.1]),
            fluxes=np.array([1.0, 1.0]),
        ),
    )
    pred = {
        "pred_fluxes": np.array([[1.0, 1.0]]),
        "nebular_lines_fluxes": np.array([[2.0, 2.0]]),
        "redshift_fit": np.array([0.0]),
    }

    variance = _median_effective_variance(fitter, pred)

    nebular_sigma = np.expm1(np.log(10.0) * 0.1)
    nebular_variance = (2.0 * nebular_sigma) ** 2
    np.testing.assert_allclose(
        variance,
        [0.1**2 + nebular_variance + 1.0e16, 0.1**2 + nebular_variance],
    )


def test_plot_corner_writes_output_and_calls_corner(tmp_path, monkeypatch):
    captured = {}
    fake_corner_module = types.ModuleType("corner")

    def _corner(data, labels=None, truths=None, **kwargs):
        captured["data"] = data
        captured["labels"] = labels
        captured["truths"] = truths
        captured["kwargs"] = kwargs
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot([0.0, 1.0], [0.0, 1.0])
        return fig

    fake_corner_module.corner = _corner
    monkeypatch.setitem(sys.modules, "corner", fake_corner_module)

    output = tmp_path / "corner.pdf"
    fig = plot_corner(
        {
            "alpha": np.array([1.0, 2.0, 3.0]),
            "vector_site": np.ones((3, 2)),
            "beta": np.array([3.0, 2.0, 1.0]),
        },
        output_path=output,
        params=["beta", "alpha"],
        labels={"beta": "Beta", "alpha": "Alpha"},
        truths={"beta": 2.0},
        bins=4,
    )

    assert fig is not None
    assert output.exists()
    assert output.stat().st_size > 0
    assert captured["data"].shape == (3, 2)
    np.testing.assert_allclose(captured["data"][:, 0], [3.0, 2.0, 1.0])
    np.testing.assert_allclose(captured["data"][:, 1], [1.0, 2.0, 3.0])
    assert captured["labels"] == ["Beta", "Alpha"]
    assert captured["truths"] == [2.0, None]
    assert captured["kwargs"]["bins"] == 4
    np.testing.assert_allclose(captured["kwargs"]["levels"], 1.0 - np.exp(-0.5 * np.array([1.0, 2.0, 3.0]) ** 2))
    assert captured["kwargs"]["quantiles"] == (0.16, 0.5, 0.84)
    assert captured["kwargs"]["title_quantiles"] == (0.16, 0.5, 0.84)
    assert captured["kwargs"]["show_titles"] is True
    assert captured["kwargs"]["smooth"] == 1.0
    assert captured["kwargs"]["smooth1d"] == 1.0
    assert captured["kwargs"]["plot_datapoints"] is False
    assert captured["kwargs"]["fill_contours"] is True
    assert captured["kwargs"]["title_kwargs"] == {"fontsize": 8}
    assert captured["kwargs"]["title_fmt"] == ".3g"


def test_plot_corner_allows_default_overrides(monkeypatch):
    captured = {}
    fake_corner_module = types.ModuleType("corner")

    def _corner(data, labels=None, truths=None, **kwargs):
        captured["kwargs"] = kwargs
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot([0.0, 1.0], [0.0, 1.0])
        return fig

    fake_corner_module.corner = _corner
    monkeypatch.setitem(sys.modules, "corner", fake_corner_module)

    plot_corner(
        {"alpha": np.array([1.0, 2.0, 3.0])},
        levels=[0.5],
        quantiles=[0.25, 0.75],
        title_quantiles=[0.1, 0.5, 0.9],
        show_titles=False,
        smooth=0.5,
        smooth1d=None,
        plot_datapoints=True,
        fill_contours=False,
        title_kwargs={"fontsize": 6},
        title_fmt=".2f",
    )

    assert captured["kwargs"]["levels"] == [0.5]
    assert captured["kwargs"]["quantiles"] == [0.25, 0.75]
    assert captured["kwargs"]["title_quantiles"] == [0.1, 0.5, 0.9]
    assert captured["kwargs"]["show_titles"] is False
    assert captured["kwargs"]["smooth"] == 0.5
    assert captured["kwargs"]["smooth1d"] is None
    assert captured["kwargs"]["plot_datapoints"] is True
    assert captured["kwargs"]["fill_contours"] is False
    assert captured["kwargs"]["title_kwargs"] == {"fontsize": 6}
    assert captured["kwargs"]["title_fmt"] == ".2f"


def test_plot_corner_skips_constant_default_params(monkeypatch):
    captured = {}
    fake_corner_module = types.ModuleType("corner")

    def _corner(data, labels=None, truths=None, **kwargs):
        captured["data"] = data
        captured["labels"] = labels
        captured["truths"] = truths
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot([0.0, 1.0], [0.0, 1.0])
        return fig

    fake_corner_module.corner = _corner
    monkeypatch.setitem(sys.modules, "corner", fake_corner_module)

    fig = plot_corner(
        {
            "constant": np.array([2.0, 2.0, 2.0]),
            "dynamic": np.array([1.0, 2.0, 3.0]),
        }
    )

    assert fig is not None
    assert captured["data"].shape == (3, 1)
    np.testing.assert_allclose(captured["data"][:, 0], [1.0, 2.0, 3.0])
    assert captured["labels"] == ["dynamic"]


def test_plot_corner_rejects_explicit_constant_param(monkeypatch):
    fake_corner_module = types.ModuleType("corner")
    fake_corner_module.corner = lambda *args, **kwargs: plt.figure()
    monkeypatch.setitem(sys.modules, "corner", fake_corner_module)

    with pytest.raises(ValueError, match="has no dynamic range"):
        plot_corner({"constant": np.array([2.0, 2.0, 2.0])}, params=["constant"])


def test_plot_corner_rejects_all_constant_default_params(monkeypatch):
    fake_corner_module = types.ModuleType("corner")
    fake_corner_module.corner = lambda *args, **kwargs: plt.figure()
    monkeypatch.setitem(sys.modules, "corner", fake_corner_module)

    with pytest.raises(RuntimeError, match="dynamic range"):
        plot_corner({"constant": np.array([2.0, 2.0, 2.0])})


def test_plot_trace_writes_grouped_chain_samples(tmp_path):
    class _MCMC:
        def __init__(self):
            self.grouped = None

        def get_samples(self, group_by_chain=False):
            self.grouped = group_by_chain
            return {
                "alpha": np.array([[1.0, 2.0, 3.0], [1.5, 2.5, 3.5]]),
                "vector_site": np.ones((2, 3, 2)),
                "beta": np.array([[3.0, 2.0, 1.0], [3.5, 2.5, 1.5]]),
            }

    class _Fitter:
        def __init__(self):
            self.mcmc = _MCMC()
            self.samples = {"alpha": np.array([-1.0])}
            self.nuts_result = {"mcmc": self.mcmc}

    fitter = _Fitter()
    output = tmp_path / "trace.pdf"
    fig = plot_trace(fitter, output_path=output, params=["beta", "alpha"])

    assert fitter.mcmc.grouped is True
    assert fig is not None
    assert output.exists()
    assert output.stat().st_size > 0
    assert [ax.get_ylabel() for ax in fig.axes] == ["beta", "alpha"]
    assert len(fig.axes[0].lines) == 2
    assert fig.axes[0].yaxis.label.get_size() == 8
    assert fig.axes[-1].xaxis.label.get_size() == 9
    assert {tick.get_fontsize() for ax in fig.axes for tick in ax.get_xticklabels() + ax.get_yticklabels()} == {8.0}


def test_grouped_trace_samples_hide_internal_reparameterization_sites():
    class _MCMC:
        def get_samples(self, group_by_chain=False):
            assert group_by_chain is True
            return {
                "scale": np.ones((1, 3)),
                "scale_pivot": np.zeros((1, 3)),
            }

    fitter = types.SimpleNamespace(
        nuts_result={
            "mcmc": _MCMC(),
            "reparameterized_sites": {"scale": "scale_pivot"},
        },
        samples={"scale": np.ones(3)},
    )

    samples, grouped = _grouped_trace_samples(fitter)
    assert grouped is True
    assert set(samples) == {"scale"}


def test_jaxsedfit_corner_and_trace_methods_delegate(monkeypatch):
    import jaxsedfit.plotting.sed as plotting
    from jaxsedfit.fitting.core import JAXSEDFit
    from jaxsedfit.fitting.results import FitResult, PredictionResult

    calls = {}

    def _plot_corner(fitter, **kwargs):
        calls["corner"] = (fitter, kwargs)
        return "corner"

    def _plot_trace(fitter, **kwargs):
        calls["trace"] = (fitter, kwargs)
        return "trace"

    def _plot_fit_sed(fitter, **kwargs):
        calls["sed"] = (fitter, kwargs)
        return "sed"

    # The fitter methods import these lazily from jaxsedfit.plotting.sed.
    monkeypatch.setattr(plotting, "plot_corner", _plot_corner)
    monkeypatch.setattr(plotting, "plot_trace", _plot_trace)
    monkeypatch.setattr(plotting, "plot_fit_sed", _plot_fit_sed)
    fitter = object.__new__(JAXSEDFit)
    fitter.predict = lambda **kwargs: {"pred_fluxes": np.array([[1.0], [3.0]])}

    assert fitter.plot_sed(output_path="sed.pdf") == "sed"
    assert fitter.plot_corner(output_path="corner.pdf", params=["alpha"]) == "corner"
    assert fitter.plot_trace(output_path="trace.pdf", params=["beta"]) == "trace"
    result = FitResult(fitter=fitter, samples={}, median={}, method="map")
    pred = result.predict()
    assert isinstance(pred, PredictionResult)
    np.testing.assert_allclose(pred.median["pred_fluxes"], [2.0])
    assert result.plot_corner(output_path="result_corner.pdf") == "corner"
    assert result.plot_trace(output_path="result_trace.pdf") == "trace"
    assert calls["sed"][0] is fitter
    assert calls["sed"][1]["output_path"] == "sed.pdf"
    assert calls["corner"][0] is fitter
    assert calls["corner"][1]["output_path"] == "result_corner.pdf"
    assert calls["trace"][0] is fitter
    assert calls["trace"][1]["output_path"] == "result_trace.pdf"


def test_spectral_legend_and_likelihood_scale_residuals():
    from jaxsedfit.plotting.spectral import plot_fig

    wave = np.linspace(3100.0, 3300.0, 5)
    zeros = np.zeros_like(wave)
    flux = np.arange(1., 6.)
    spec = types.SimpleNamespace(
        wave=wave, flux=flux, err=np.ones(5), err_effective=np.full(5, 2.),
        wave_prereduced=wave, flux_prereduced=flux, model_total=np.full(5, 3.),
        f_pl_model=np.ones(5), host=zeros, f_fe_mgii_model=zeros, f_fe_balmer_model=zeros,
        f_bc_model=zeros, f_line_model=zeros, save_fig=False,
        custom_components={"jaxsedfit_torus": np.full(5, 2.)},
    )
    plot_fig(spec, show_plot=False, show_title=False, plot_1sigma=False)
    try:
        top, lower = spec.fig.axes
        np.testing.assert_allclose(top.get_xlim(), [3098, 3302])
        assert {"Torus", "power law"} <= set(top.get_legend_handles_labels()[1])
        np.testing.assert_allclose(lower.lines[0].get_ydata(), (flux - 3.) / 2.)
        assert [t.get_text() for t in lower.texts] == [r"$\chi^2/N = 0.50$"]
    finally:
        plt.close(spec.fig)


def test_spectrum_zoom_preserves_pixels_and_flags_off_scale_predictions():
    from jaxsedfit.plotting.spectral import _scale_spectrum_panel

    wave = np.arange(1001, dtype=float)
    flux = np.full_like(wave, 10.0)
    flux[20:23] = [100, 500, 200]
    flux[700] = -1000
    flux[-1] = np.nan
    model = np.full_like(wave, 10.0)
    model[0] = 1e6
    points = ([-300, 40, 700], None, [10, 800, -50], None)
    fig, ax = plt.subplots()
    try:
        _scale_spectrum_panel(ax, wave, flux, [model], points)
        np.testing.assert_allclose(ax.get_ylim(), [-0.495, 11.])
        np.testing.assert_allclose(ax.collections[0].get_offsets(), [[0, 11.], [21, 11.]])
        np.testing.assert_allclose(ax.collections[1].get_offsets(), [[700, -0.495]])
        assert [line.get_marker() for line in ax.lines] == ["^", "v"]
        np.testing.assert_allclose(ax.lines[0].get_data(), [[40], [10.6]])
        np.testing.assert_allclose(ax.lines[1].get_data(), [[700], [-0.095]])
        assert ax.get_legend_handles_labels()[1] == ["Off-scale PSF"]
    finally:
        plt.close(fig)


def test_spectrum_limits_follow_valid_pixels_and_mark_each_peak():
    from jaxsedfit.plotting.spectral import _scale_spectrum_panel

    wave = np.arange(1000, dtype=float)
    flux = np.full_like(wave, 10.0)
    flux[20:23] = [100, 500, 200]
    flux[700] = 1000
    flux[2] = np.nan
    wave[6] = np.nan
    flux[6] = 2000
    fig, (ax, resid) = plt.subplots(2, sharex=True)
    try:
        ax.plot(wave, flux)
        resid.set_ylim(-5, 5)
        xlim = ax.get_xlim()
        _scale_spectrum_panel(ax, wave, flux)
        np.testing.assert_allclose(ax.get_ylim(), [-0.495, 11])
        np.testing.assert_allclose(ax.collections[0].get_offsets(), [[21, 11], [700, 11]])
        np.testing.assert_allclose(ax.get_xlim(), xlim)
        np.testing.assert_allclose(resid.get_ylim(), [-5, 5])
    finally:
        plt.close(fig)


def test_residual_zoom_retains_clipped_measurements_in_statistic():
    from jaxsedfit.plotting.sed import _label_residual_chi2
    from jaxsedfit.plotting.spectral import _scale_residual_panel

    fig, ax = plt.subplots()
    try:
        residual = np.array([0., 1., 1., -10., 20., np.nan])
        _scale_residual_panel(ax, np.arange(6), residual)
        _label_residual_chi2(ax, residual)
        limit = 3 * 1.4826
        np.testing.assert_allclose(ax.get_ylim(), [-limit, limit])
        np.testing.assert_allclose(ax.collections[0].get_offsets(), [[4, 0.90 * limit]])
        np.testing.assert_allclose(ax.collections[1].get_offsets(), [[3, -0.90 * limit]])
        assert ax.texts[0].get_text() == r"$\chi^2/N = 100.40$"
    finally:
        plt.close(fig)


@pytest.mark.parametrize("value", [np.nan, 0.0, -1.0])
def test_unusable_spectrum_preserves_axis_limits(value):
    from jaxsedfit.plotting.spectral import _scale_spectrum_panel

    fig, ax = plt.subplots()
    try:
        ax.set_ylim(-10, 10)
        _scale_spectrum_panel(ax, np.arange(20), np.full(20, value))
        np.testing.assert_allclose(ax.get_ylim(), [-10, 10])
    finally:
        plt.close(fig)


def test_spectrum_panel_retains_negative_components_and_marks_model_extrema(monkeypatch):
    from jaxsedfit.plotting import spectral

    wave = np.arange(1000, dtype=float) + 3000
    flux = np.full_like(wave, 10.0)
    model = flux.copy()
    model[100] = 100.0
    upper = model.copy()
    upper[200] = 50.0
    zero = np.zeros_like(wave)
    bal = np.full_like(wave, -3.0)
    fitter = types.SimpleNamespace(
        wave=wave, wave_prereduced=wave, flux=flux, flux_prereduced=flux,
        model_total=model, host=zero, f_pl_model=zero,
        f_fe_mgii_model=zero, f_fe_balmer_model=zero,
        f_bc_model=zero, f_line_model=zero,
        custom_components={"bal_civ": bal},
        pred_bands={"total_model": (flux, upper), "bal_civ": (bal - 1, bal + 1)},
        save_fig=False,
    )
    monkeypatch.setattr(spectral, "observed_photometry_for_plot", lambda *args: None)
    monkeypatch.setattr(spectral, "synthetic_photometry_for_plot", lambda *args, **kwargs: None)
    spectral.plot_fig(fitter, show_plot=False, plot_residual=False)
    try:
        ax = fitter.fig.axes[0]
        np.testing.assert_allclose(ax.get_ylim(), [-4.4, 11.0])
        np.testing.assert_allclose(ax.collections[-1].get_offsets(), [[wave[100], 11], [wave[200], 11]])
    finally:
        plt.close(fitter.fig)
