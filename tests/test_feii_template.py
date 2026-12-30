"""The default Fe II composite uses Tsuzuki at 2200-3500 A.

The vendored files ``fe_uv.txt`` and ``fe_optical.txt`` are copied unchanged
from jaxqsofit. Both are rest-frame f_lambda in erg/s/cm2/A with log10
wavelengths in column 0. As in jaxqsofit, negative values are clipped and the
optical piece is kept at 3686-7484 A. Unlike jaxqsofit, which rescales each
piece to its own 99th percentile, jaxsedfit keeps the two files' native
relative flux scale and multiplies both pieces by one common factor, chosen so
that the mean of the template over the 4434-4684 A optical Fe II band keeps the
value of the previous default template. ``feii_norm`` therefore keeps its
meaning as the optical Fe II strength, and the UV-to-optical ratio at
``log_feii_op_over_uv = 0`` is the one in the files.
"""

from hashlib import sha256
from importlib import resources
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from numpyro.handlers import seed, substitute, trace

from jaxsedfit.config import FEII_TEMPLATE_NAME, AGNConfig, FeIITemplate, FilterSet
from jaxsedfit.context.build import build_model_context
from jaxsedfit.context.templates import (
    _TEMPLATE_CACHE,
    FEII_OPTICAL_BAND_A,
    FEII_OPTICAL_BAND_MEAN,
    _load_templates,
)
from jaxsedfit.spectral.api import SpectralComponentConfig, evaluate_joint_spectral_components
from jaxsedfit.spectral.model import FEII_UV_OPTICAL_SPLIT_A, _fe_template_component, feii_optical_scale

from test_model_assembly import _cfg, _deterministic_trace, _fixed_component_data, _patch_ssp, _site

_JAXQSOFIT_FILE_HASHES = {
    # jaxqsofit commit 1e75ce5, src/jaxqsofit/data/
    "fe_uv.txt": "f2bbdd82c6c66337f61e858fe7abd0c9666eee586818fc9db1e06567a659eb7d",
    "fe_optical.txt": "096c6ed6ca2f97a401ffca24b2d8577d46c699d06fe77569cb491aa15a6ee300",
}


def _resource(name):
    return resources.files("jaxsedfit").joinpath("resources/templates", name)


def _native_pieces():
    """The two template pieces at their native relative flux scale."""
    uv = np.genfromtxt(str(_resource("fe_uv.txt")))
    op = np.genfromtxt(str(_resource("fe_optical.txt")))
    uv_wave, uv_flux = 10.0 ** uv[:, 0], np.maximum(uv[:, 1], 0.0)
    from io import BytesIO
    from jaxsedfit.context.tsuzuki import uv_table

    ts_wave, ts_flux = np.loadtxt(BytesIO(uv_table()), unpack=True)
    mask = (uv_wave >= 2200) & (uv_wave <= 3500)
    uv_flux[mask] = np.interp(uv_wave[mask], ts_wave, ts_flux)
    op_wave, op_flux = 10.0 ** op[:, 0], np.maximum(op[:, 1], 0.0)
    keep = (op_wave > 3686.0) & (op_wave < 7484.0)
    return uv_wave, uv_flux, _air_to_vacuum(op_wave[keep]), op_flux[keep]


def _air_to_vacuum(wave_air):
    """Air to vacuum wavelength [A] (Morton 2000, the SDSS / IAU convention)."""
    sigma2 = (1.0e4 / np.asarray(wave_air, dtype=float)) ** 2
    return wave_air * (1.0 + 8.34254e-5 + 2.406147e-2 / (130.0 - sigma2) + 1.5998e-4 / (38.9 - sigma2))


def _band_mean(wave, flux, lo, hi):
    grid = np.union1d(wave[(wave > lo) & (wave < hi)], [lo, hi])
    return np.trapezoid(np.interp(grid, wave, flux), grid) / (hi - lo)


def _default_templates():
    _TEMPLATE_CACHE.clear()
    holder = SimpleNamespace(
        agn=AGNConfig(fit_agn=True),
        spectroscopy_list=[],
        galaxy=SimpleNamespace(fit_host=False, use_energy_balance=False, dust_alpha=2.0),
    )
    return _load_templates(holder)


def test_vendored_feii_files_are_unchanged_jaxqsofit_copies():
    for name, expected in _JAXQSOFIT_FILE_HASHES.items():
        assert sha256(_resource(name).read_bytes()).hexdigest() == expected


def test_old_grahsp_feii_file_is_no_longer_shipped():
    assert not _resource("Fe_d11-m20-20.5.txt").is_file()


def test_default_feii_template_name_is_tsuzuki():
    assert FEII_TEMPLATE_NAME == "composite_with_full_Tsuzuki06_UV_2200_3500"
    assert FeIITemplate().name == "composite_with_full_Tsuzuki06_UV_2200_3500"


def test_default_template_is_the_native_composite_with_one_common_scale():
    templates = _default_templates()
    wave, flux = templates.feii_wave, templates.feii_lumin
    uv_wave, uv_flux, op_wave, op_flux = _native_pieces()

    assert np.all(np.diff(wave) > 0.0)
    assert np.all(flux >= 0.0)
    # One common factor on both pieces: exactly the native file values elsewhere.
    scale = FEII_OPTICAL_BAND_MEAN / _band_mean(op_wave, op_flux, *FEII_OPTICAL_BAND_A)
    np.testing.assert_allclose(np.interp(uv_wave, wave, flux), scale * uv_flux, rtol=1.0e-12, atol=0.0)
    np.testing.assert_allclose(np.interp(op_wave, wave, flux), scale * op_flux, rtol=1.0e-12, atol=0.0)
    assert wave[0] == pytest.approx(uv_wave[0], rel=1.0e-12)
    assert wave[-1] == pytest.approx(op_wave[-1], rel=1.0e-12)


def test_gap_between_the_pieces_is_filled_by_linear_interpolation():
    """3500-3686 A: f_lambda runs linearly from the last UV pixel to the first optical pixel."""
    templates = _default_templates()
    wave, flux = templates.feii_wave, templates.feii_lumin
    uv_wave, uv_flux, op_wave, op_flux = _native_pieces()
    scale = FEII_OPTICAL_BAND_MEAN / _band_mean(op_wave, op_flux, *FEII_OPTICAL_BAND_A)
    gap = (wave > uv_wave[-1]) & (wave < op_wave[0])
    assert np.count_nonzero(gap) > 10
    # The bridge was constructed before the UV replacement.
    uv_flux[-1] = np.loadtxt(str(_resource("fe_uv.txt")))[-1, 1]
    expected = scale * np.interp(wave[gap], [uv_wave[-1], op_wave[0]], [uv_flux[-1], op_flux[0]])
    np.testing.assert_allclose(flux[gap], expected, rtol=1.0e-12, atol=0.0)
    assert np.all(flux[gap] > 0.0)
    # Continuous: no step at either end of the gap larger than one interpolation step.
    edges = np.flatnonzero(gap)
    joined = flux[edges[0] - 1: edges[-1] + 2]
    step = scale * abs(uv_flux[-1] - op_flux[0]) * np.max(np.diff(wave[edges[0] - 1: edges[-1] + 2])) / (op_wave[0] - uv_wave[-1])
    assert np.max(np.abs(np.diff(joined))) <= step * (1.0 + 1.0e-9)


def test_optical_piece_is_converted_from_air_to_vacuum():
    """Boroson & Green (1992) is in air; the UV piece and the line table are in vacuum."""
    templates = _default_templates()
    wave, flux = templates.feii_wave, templates.feii_lumin
    op = np.genfromtxt(str(_resource("fe_optical.txt")))
    op_air = 10.0 ** op[:, 0]
    op_air = op_air[(op_air > 3686.0) & (op_air < 7484.0)]
    red = wave >= _air_to_vacuum(op_air[0]) * (1.0 - 1.0e-12)
    np.testing.assert_allclose(wave[red], _air_to_vacuum(op_air), rtol=1.0e-12)
    # About 84 km/s at 4500 A.
    shift_kms = 299792.458 * (_air_to_vacuum(4500.0) / 4500.0 - 1.0)
    assert shift_kms == pytest.approx(84.0, abs=1.0)
    # The Fe II multiplet 42 line at 5169.03 A (air) peaks at its vacuum wavelength, 5170.47 A.
    window = (wave > 5150.0) & (wave < 5190.0)
    i = np.argmax(flux[window])
    w, f = wave[window][i - 1 : i + 2], flux[window][i - 1 : i + 2]
    peak = w[1] + 0.5 * (f[0] - f[2]) / (f[0] - 2.0 * f[1] + f[2]) * 0.5 * (w[2] - w[0])
    assert 299792.458 * (peak / 5170.47 - 1.0) == pytest.approx(0.0, abs=20.0)


def test_feii_norm_keeps_its_optical_meaning():
    templates = _default_templates()
    # The previous default template had this mean over 4434-4684 A.
    assert FEII_OPTICAL_BAND_A == (4434.0, 4684.0)
    assert FEII_OPTICAL_BAND_MEAN == pytest.approx(0.274125, abs=5.0e-7)
    assert _band_mean(templates.feii_wave, templates.feii_lumin, *FEII_OPTICAL_BAND_A) == pytest.approx(
        FEII_OPTICAL_BAND_MEAN, rel=1.0e-10
    )


def test_template_keeps_the_native_uv_to_optical_flux_ratio():
    """Both files are I Zw 1 f_lambda in erg/s/cm2/A: their flux ratio is kept."""
    templates = _default_templates()
    uv_wave, uv_flux, op_wave, op_flux = _native_pieces()
    expected_ratio = _band_mean(uv_wave, uv_flux, 2200.0, 3090.0) / _band_mean(op_wave, op_flux, 4434.0, 4684.0)
    ratio = _band_mean(templates.feii_wave, templates.feii_lumin, 2200.0, 3090.0) / FEII_OPTICAL_BAND_MEAN
    assert ratio == pytest.approx(expected_ratio, rel=1.0e-10)
    # Mean f_lambda over 2200-3090 A over the mean over 4434-4684 A in the raw files.
    assert ratio == pytest.approx(2.638666, rel=1.0e-4)
    # Tsuzuki et al. (2006) bands U1 (2200-2660 A) and O1 (4400-4700 A), integrated fluxes.
    u1 = _band_mean(templates.feii_wave, templates.feii_lumin, 2200.0, 2660.0) * 460.0
    o1 = _band_mean(templates.feii_wave, templates.feii_lumin, 4400.0, 4700.0) * 300.0
    assert u1 / o1 == pytest.approx(4.489556, rel=1.0e-3)


def test_uv_optical_split_falls_between_the_two_pieces():
    templates = _default_templates()
    wave, flux = templates.feii_wave, templates.feii_lumin
    uv_wave, uv_flux, op_wave, op_flux = _native_pieces()
    assert uv_wave[-1] < FEII_UV_OPTICAL_SPLIT_A < op_wave[0]

    scaled = np.asarray(flux * feii_optical_scale(wave, np.log(2.5)))
    blue, red = wave < FEII_UV_OPTICAL_SPLIT_A, wave >= FEII_UV_OPTICAL_SPLIT_A
    np.testing.assert_allclose(scaled[blue], flux[blue], rtol=1.0e-12)
    np.testing.assert_allclose(scaled[red], 2.5 * flux[red], rtol=1.0e-12)


def test_shared_amplitude_matches_jaxqsofit_separate_pieces():
    """Broadening the combined template equals broadening the two pieces separately."""
    templates = _default_templates()
    uv_wave, uv_flux, op_wave, op_flux = _native_pieces()
    scale = FEII_OPTICAL_BAND_MEAN / _band_mean(op_wave, op_flux, *FEII_OPTICAL_BAND_A)
    wave = np.geomspace(1300.0, 7300.0, 4000)
    norm, log_ratio, fwhm, shift = 2.0, np.log(0.6), 3000.0, 0.001

    combined = _fe_template_component(
        wave,
        templates.feii_wave,
        templates.feii_lumin * feii_optical_scale(templates.feii_wave, log_ratio),
        norm,
        fwhm,
        shift,
    )
    # As in jaxqsofit, Fe_op_norm = Fe_uv_norm * exp(log_Fe_op_over_uv); here with shared width and shift.
    separate = _fe_template_component(wave, uv_wave, scale * uv_flux, norm, fwhm, shift) + _fe_template_component(
        wave, op_wave, scale * op_flux, norm * np.exp(log_ratio), fwhm, shift
    )
    combined, separate = np.asarray(combined), np.asarray(separate)
    # jaxqsofit cuts each broadened piece at the end of its own grid, so it
    # drops the broadened wings that spill into the 3500-3686 A gap; the
    # combined template keeps them and adds the linear bridge across the gap.
    # Away from the gap the two agree.
    away = (wave < 3400.0) | (wave > 3800.0)
    assert np.max(np.abs(combined - separate)[away]) < 2.0e-3 * np.max(separate)
    assert np.all(combined[~away] >= separate[~away] - 2.0e-3 * np.max(separate))


def test_spectral_feii_component_reproduces_the_template_flambda_shape():
    """Units round trip: the mJy Fe II model divided by lambda^2 is the template f_lambda shape."""
    templates = _default_templates()
    wave_obs = np.geomspace(1500.0, 7000.0, 3000)
    fwhm = 2500.0
    fn = substitute(
        seed(evaluate_joint_spectral_components, jax.random.PRNGKey(3)),
        data={
            "spectral_feii_norm": 1.0,
            "spectral_feii_fwhm": fwhm,
            "spectral_feii_shift": 0.0,
            "spectral_feii_log_op_over_uv": 0.0,
        },
    )
    tr = trace(fn).get_trace(
        wave_obs=wave_obs,
        redshift=0.0,
        continuum_mjy=np.zeros_like(wave_obs),
        config=SpectralComponentConfig(
            use_lines=False, use_feii=True, use_balmer_continuum=False, feii_fnu_pivot_rest=4575.0
        ),
        feii_template_wave_rest=templates.feii_wave,
        feii_template_flux=templates.feii_lumin,
    )
    feii_fnu = np.asarray(tr["spectral_feii_model"]["value"])
    expected_flambda = np.asarray(
        _fe_template_component(wave_obs, templates.feii_wave, templates.feii_lumin, 1.0, fwhm, 0.0)
    )
    flambda = feii_fnu / wave_obs**2
    strong = expected_flambda > 0.05 * expected_flambda.max()
    ratio = flambda[strong] / expected_flambda[strong]
    np.testing.assert_allclose(ratio, np.median(ratio), rtol=1.0e-6)


def _contexts(monkeypatch):
    _patch_ssp(monkeypatch)
    _TEMPLATE_CACHE.clear()

    def _default_feii(cfg):
        cfg.agn.feii_template = FeIITemplate()
        return cfg

    photometry = _default_feii(_cfg(fit_host=False, n_wave=512))
    spectrum = _default_feii(_cfg(spectroscopy_enabled=True, fit_host=False, n_wave=256))
    spectrum.photometry = None
    spectrum.filters = FilterSet()
    joint = _default_feii(_cfg(spectroscopy_enabled=True, fit_host=False, n_wave=256))
    for cfg in (spectrum, joint):
        cfg.agn.fit_lines = False
        cfg.agn.use_smart_line_priors = False
    return {name: (cfg, build_model_context(cfg)) for name, cfg in
            (("photometry", photometry), ("spectrum", spectrum), ("joint", joint))}


def test_all_three_modes_load_the_tsuzuki_template(monkeypatch):
    reference = _default_templates()
    for name, (cfg, context) in _contexts(monkeypatch).items():
        assert cfg.agn.feii_template.name == "composite_with_full_Tsuzuki06_UV_2200_3500", name
        np.testing.assert_array_equal(context.templates.feii_wave, reference.feii_wave)
        np.testing.assert_array_equal(context.templates.feii_lumin, reference.feii_lumin)
        expected = np.interp(context.rest_wave, reference.feii_wave, reference.feii_lumin, left=0.0, right=0.0)
        np.testing.assert_allclose(np.asarray(context.feii_template_on_rest_jax), expected, rtol=1.0e-12, atol=0.0)


def test_native_sed_feii_is_the_template_times_the_amplitude(monkeypatch):
    _, context = _contexts(monkeypatch)["photometry"]
    # Negligible dust, so the plotted (attenuated) component is the intrinsic one.
    data = {**_fixed_component_data(), "log_ebv_gal": np.array(np.log(1.0e-12)), "log_ebv_agn": np.array(np.log(1.0e-12))}
    tr = _deterministic_trace(context, data)
    feii = _site(tr, "feii_rest_sed")
    template = np.asarray(context.feii_template_on_rest_jax)
    op = np.where(np.asarray(context.rest_wave) >= FEII_UV_OPTICAL_SPLIT_A, np.exp(float(_site(tr, "log_feii_op_over_uv"))), 1.0)
    shape = template * op
    nonzero = shape > 0.0
    assert np.any(nonzero)
    ratio = feii[nonzero] / shape[nonzero]
    np.testing.assert_allclose(ratio, ratio[0], rtol=1.0e-10)


def test_joint_spectral_and_native_feii_use_the_same_template(monkeypatch):
    import jaxsedfit.model.joint_spectrum as model_module

    contexts = _contexts(monkeypatch)
    _, context = contexts["joint"]
    seen = []
    real = model_module._evaluate_spectral_components

    def _spy(wave_obs, redshift, continuum_mjy, cfg, prior_config, feii_wave, feii_flux, *args, **kwargs):
        seen.append((np.asarray(feii_wave), np.asarray(feii_flux)))
        return real(wave_obs, redshift, continuum_mjy, cfg, prior_config, feii_wave, feii_flux, *args, **kwargs)

    monkeypatch.setattr("jaxsedfit.model.sed._evaluate_spectral_components", _spy)
    _deterministic_trace(context, _fixed_component_data())
    assert seen
    for feii_wave, feii_flux in seen:
        np.testing.assert_array_equal(feii_wave, context.templates.feii_wave)
        np.testing.assert_array_equal(feii_flux, context.templates.feii_lumin)


@pytest.mark.parametrize("removed", ["BruhweilerVerner08", "jaxqsofit"])
def test_removed_template_name_raises_a_clear_error(monkeypatch, removed):
    _patch_ssp(monkeypatch)
    _TEMPLATE_CACHE.clear()
    cfg = _cfg(fit_host=False, n_wave=256)
    cfg.agn.feii_template = FeIITemplate(name=removed)
    with pytest.raises(ValueError, match=f"{removed}.*removed.*Tsuzuki"):
        build_model_context(cfg)
    with pytest.raises(ValueError, match=f"{removed}.*removed.*Tsuzuki"):
        AGNConfig(feii_template=FeIITemplate(name=removed)).validate()


def test_unknown_template_name_still_raises(monkeypatch):
    _patch_ssp(monkeypatch)
    _TEMPLATE_CACHE.clear()
    cfg = _cfg(fit_host=False, n_wave=256)
    cfg.agn.feii_template = FeIITemplate(name="NoSuchTemplate")
    with pytest.raises(ValueError, match="Unsupported Fe II template"):
        build_model_context(cfg)


def test_inline_template_arrays_are_still_accepted_under_any_name(monkeypatch):
    _patch_ssp(monkeypatch)
    _TEMPLATE_CACHE.clear()
    cfg = _cfg(fit_host=False, n_wave=256)
    cfg.agn.feii_template = FeIITemplate(
        name="BruhweilerVerner08", wave=[1000.0, 2000.0], lumin=[1.0, 0.5], wavelength_unit="angstrom"
    )
    context = build_model_context(cfg)
    np.testing.assert_array_equal(context.templates.feii_wave, [1000.0, 2000.0])


_JOINT_Z = 1.0
_JOINT_BANDS_REST = {"uv_band": (2400.0, 2600.0), "red_band": (4450.0, 4650.0)}


def _joint_feii_config(spec_rest):
    from jaxsedfit.config import (
        FilterCurve,
        FitConfig,
        GalaxyConfig,
        InferenceConfig,
        LikelihoodConfig,
        Observation,
        PhotometryData,
        SpectroscopyData,
    )

    curves = []
    for name, (lo, hi) in _JOINT_BANDS_REST.items():
        wave = np.linspace(lo * (1 + _JOINT_Z) - 1.0, hi * (1 + _JOINT_Z) + 1.0, 600)
        trans = ((wave >= lo * (1 + _JOINT_Z)) & (wave <= hi * (1 + _JOINT_Z))).astype(float)
        curves.append(FilterCurve(name=name, wave=wave.tolist(), transmission=trans.tolist()))
    spec_wave = np.geomspace(*spec_rest, 400) * (1.0 + _JOINT_Z)
    return FitConfig(
        observation=Observation(object_id="obj", redshift=_JOINT_Z),
        photometry=PhotometryData(filter_names=list(_JOINT_BANDS_REST), fluxes=[1.0] * 2, errors=[0.1] * 2),
        filters=FilterSet(curves=curves),
        galaxy=GalaxyConfig(dsps_ssp_fn="fake_feii_extrapolation.h5", n_wave=512, fit_host=False),
        agn=AGNConfig(fit_lines=False, use_smart_line_priors=False, fit_feii=True, fit_balmer_continuum=False),
        likelihood=LikelihoodConfig(variability_uncertainty=False, fit_spectrum_scale=False),
        spectroscopy=SpectroscopyData(
            wave_obs=spec_wave.tolist(),
            fluxes=np.full(spec_wave.size, 0.1).tolist(),
            errors=np.full(spec_wave.size, 0.02).tolist(),
            instrument="sdss",
        ),
        inference=InferenceConfig(map_steps=2),
    )


def _joint_feii_band_fluxes(monkeypatch, spec_rest, log_op_over_uv):
    _patch_ssp(monkeypatch)
    _TEMPLATE_CACHE.clear()
    context = build_model_context(_joint_feii_config(spec_rest))
    data = {
        **_fixed_component_data(),
        "spectral_feii_norm": np.array(0.01),
        "spectral_feii_fwhm": np.array(3000.0),
        "spectral_feii_shift": np.array(0.0),
        "spectral_feii_log_op_over_uv": np.array(log_op_over_uv),
    }
    tr = _deterministic_trace(context, data)
    index = list(_JOINT_BANDS_REST)
    covered = _site(tr, "spectral_feii_photometry")
    extrapolated = _site(tr, "spectral_extrapolated_feii_photometry")
    return {name: (covered[i], extrapolated[i]) for i, name in enumerate(index)}


def test_extrapolated_optical_feii_follows_the_fitted_optical_to_uv_ratio(monkeypatch):
    """Fe II outside the spectrum gets the same exp(log_op_over_uv) as Fe II inside it."""
    uv_only = (1800.0, 3400.0)
    base = _joint_feii_band_fluxes(monkeypatch, uv_only, 0.0)
    doubled = _joint_feii_band_fluxes(monkeypatch, uv_only, np.log(2.0))
    # The red band is outside the spectrum: all its spectral Fe II is extrapolated.
    assert base["red_band"][0] == pytest.approx(0.0, abs=1.0e-12 * abs(base["red_band"][1]))
    assert base["red_band"][1] > 0.0
    assert doubled["red_band"][1] / base["red_band"][1] == pytest.approx(2.0, rel=1.0e-6)
    # The UV band is inside the spectrum and on the UV side of the split.
    assert base["uv_band"][1] == pytest.approx(0.0, abs=1.0e-12 * abs(base["uv_band"][0]))
    assert doubled["uv_band"][0] == pytest.approx(base["uv_band"][0], rel=1.0e-9)


def test_extrapolated_feii_equals_the_in_spectrum_feii_it_replaces(monkeypatch):
    """Same state, same band: extrapolated Fe II equals the Fe II when the spectrum covers the band."""
    log_ratio = np.log(1.7)
    outside = _joint_feii_band_fluxes(monkeypatch, (1800.0, 3400.0), log_ratio)
    inside = _joint_feii_band_fluxes(monkeypatch, (1800.0, 5000.0), log_ratio)
    assert inside["red_band"][1] == pytest.approx(0.0, abs=1.0e-12 * abs(inside["red_band"][0]))
    assert outside["red_band"][1] == pytest.approx(inside["red_band"][0], rel=1.0e-6)


def test_gpl_license_text_and_notice_ship_with_the_vendored_feii_files():
    from pathlib import Path

    licenses = Path(__file__).resolve().parents[1] / "LICENSES"
    gpl = licenses / "GPL-3.0.txt"
    # The canonical text from https://www.gnu.org/licenses/gpl-3.0.txt.
    assert sha256(gpl.read_bytes()).hexdigest() == "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986"
    notice = (licenses / "THIRD_PARTY_NOTICES.md").read_text()
    section = notice[notice.index("## Fe II template (PyQSOFit / jaxqsofit)"):]
    for text in ("fe_uv.txt", "fe_optical.txt", "GPL-3.0", "[GPL-3.0.txt](GPL-3.0.txt)", "5.3.4"):
        assert text in section, text


def test_tsuzuki_cache_verifies_download_and_cached_bytes(monkeypatch, tmp_path):
    from io import BytesIO
    from jaxsedfit.context import tsuzuki

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    payload = tmp_path.name.encode()
    monkeypatch.setattr(tsuzuki, "UV_SHA256", sha256(payload).hexdigest())
    monkeypatch.setattr(tsuzuki, "urlopen", lambda *a, **kw: BytesIO(b"invalid"))
    with pytest.raises(ValueError, match="SHA-256"):
        tsuzuki.uv_table()
    path = tmp_path / "jaxsedfit" / "uvtemp.tab"
    assert not path.exists()
    monkeypatch.setattr(tsuzuki, "urlopen", lambda *a, **kw: BytesIO(payload))
    assert tsuzuki.uv_table() == payload
    monkeypatch.setattr(tsuzuki, "urlopen", lambda *a, **kw: pytest.fail("unexpected network"))
    assert tsuzuki.uv_table() == payload
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        tsuzuki.uv_table()
