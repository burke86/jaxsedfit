import numpy as np
import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from numpyro.handlers import seed, substitute, trace

from jaxsedfit.spectral.api import (
    SpectralComponentConfig,
    evaluate_joint_spectral_components,
    render_joint_feature_state,
    make_custom_component,
    make_custom_line_component,
)
from jaxsedfit.spectral.components import _apply_bal_absorption
from jaxsedfit.spectral.defaults import build_default_bal_components
from jaxsedfit.spectral.api import (
    NORMAL_LOGNORMAL_STANDARDIZATION,
    build_spectral_prior_config as build_default_prior_config,
)


def _constant_custom_component(wave, params, metadata):
    return jnp.ones_like(wave) * params["amplitude"] * metadata.get("scale", 1.0)


def _constant_bal_optical_depth(wave, params, metadata):
    del metadata
    return jnp.ones_like(wave) * params["tau_peak"]


def _fixed_bal_component(name, tau_peak, covering):
    return make_custom_component(
        name,
        {
            "tau_peak": dist.Delta(float(tau_peak)),
            "covering": dist.Delta(float(covering)),
        },
        _constant_bal_optical_depth,
        metadata={"component_type": "bal_absorption"},
    )


def test_joint_bal_identity_partial_covering_and_negative_decrement():
    wave_obs = np.linspace(1400.0, 1600.0, 9)
    continuum = np.full_like(wave_obs, 7.0)
    disk = np.full_like(wave_obs, 3.0)

    identity = seed(evaluate_joint_spectral_components, jax.random.PRNGKey(100))(
        wave_obs,
        0.0,
        continuum,
        config=SpectralComponentConfig(
            use_lines=False,
            custom_components=(_fixed_bal_component("bal_zero", 0.0, 0.4),),
        ),
        bal_continuum_mjy=disk,
    )
    np.testing.assert_allclose(identity["bal_transmission"], 1.0)
    np.testing.assert_allclose(identity["bal_decrement"], 0.0)
    np.testing.assert_allclose(identity["total"], continuum)

    absorbed = seed(evaluate_joint_spectral_components, jax.random.PRNGKey(101))(
        wave_obs,
        0.0,
        continuum,
        config=SpectralComponentConfig(
            use_lines=False,
            custom_components=(
                _fixed_bal_component("bal_partial", np.log(2.0), 0.4),
            ),
        ),
        bal_continuum_mjy=disk,
    )
    expected_transmission = 0.8
    np.testing.assert_allclose(absorbed["bal_transmission"], expected_transmission)
    np.testing.assert_allclose(absorbed["bal_decrement"], -0.6)
    np.testing.assert_allclose(absorbed["custom"]["bal_partial"], -0.6)
    np.testing.assert_allclose(absorbed["total"], 6.4)


def test_bal_tilt_scales_compact_light_once_and_preserves_gradient():
    wave = np.array([3800.0, 5000.0, 6200.0, 7200.0, 9000.0])
    disk = np.linspace(3.0, 1.0, wave.size)
    protected = 2.0
    cfg = SpectralComponentConfig(
        use_lines=False,
        multiplicative_tilt=True,
        custom_components=(_fixed_bal_component("trough", np.log(2.0), 0.4),),
    )

    def evaluate(tilt):
        with seed(rng_seed=0), substitute(data={"spectral_continuum_tilt": tilt}):
            return evaluate_joint_spectral_components(
                wave, 1.5, disk + protected, config=cfg, bal_continuum_mjy=disk,
            )

    tilt = -0.3
    ratio = wave / np.median(wave)
    expected = (protected + 0.8 * disk) * ratio**tilt
    result = evaluate(tilt)
    np.testing.assert_allclose(result["total"], expected, rtol=1e-12)
    np.testing.assert_allclose(result["bal_decrement"], -0.2 * disk * ratio**tilt)
    np.testing.assert_allclose(result["custom"]["trough"], result["bal_decrement"])
    np.testing.assert_allclose(
        jax.jacfwd(lambda t: evaluate(t)["total"])(tilt), expected * np.log(ratio), atol=1e-12,
    )


def test_saturated_bal_cannot_over_subtract_tilted_continuum():
    wave = np.linspace(3000.0, 9000.0, 17)
    disk = np.full_like(wave, 2.0)
    cfg = SpectralComponentConfig(
        use_lines=False,
        multiplicative_tilt=True,
        custom_components=tuple(_fixed_bal_component(name, 100.0, 1.0) for name in ("a", "b", "c")),
    )
    with seed(rng_seed=0), substitute(data={"spectral_continuum_tilt": -0.6}):
        result = evaluate_joint_spectral_components(wave, 0.0, disk, config=cfg)
    unabsorbed = disk * (wave / np.median(wave)) ** -0.6
    np.testing.assert_allclose(result["total"], 1e-6 * unabsorbed, atol=1e-12)
    np.testing.assert_allclose(sum(result["custom"].values()), result["total"] - unabsorbed, atol=1e-12, rtol=0.0)


def test_joint_multiple_bal_transmissions_multiply():
    wave_obs = np.linspace(1400.0, 1600.0, 9)
    disk = np.full_like(wave_obs, 3.0)
    cfg = SpectralComponentConfig(
        use_lines=False,
        custom_components=(
            _fixed_bal_component("bal_a", np.log(2.0), 0.4),
            _fixed_bal_component("bal_b", np.log(3.0), 0.5),
        ),
    )
    result = seed(evaluate_joint_spectral_components, jax.random.PRNGKey(102))(
        wave_obs,
        0.0,
        np.full_like(wave_obs, 7.0),
        config=cfg,
        bal_continuum_mjy=disk,
    )

    expected_transmission = 0.8 * (2.0 / 3.0)
    np.testing.assert_allclose(result["bal_transmission"], expected_transmission)
    np.testing.assert_allclose(result["bal_decrement"], 3.0 * (expected_transmission - 1.0))
    np.testing.assert_allclose(
        result["custom"]["bal_a"] + result["custom"]["bal_b"],
        result["bal_decrement"],
    )
    np.testing.assert_allclose(result["total"], 7.0 + 3.0 * (expected_transmission - 1.0))


def test_bal_absorption_leaves_host_torus_and_narrow_components_unchanged():
    wave = jnp.arange(4.0)
    bal = _fixed_bal_component("bal", np.log(2.0), 0.5)
    additive = make_custom_component(
        "additive", {"amplitude": dist.Delta(1.0)}, _constant_custom_component
    )
    broad = make_custom_line_component(
        "custom_broad",
        {"amplitude": dist.Delta(3.0)},
        _constant_custom_component,
        line_kind="broad",
    )
    narrow = make_custom_line_component(
        "custom_narrow",
        {"amplitude": dist.Delta(5.0)},
        _constant_custom_component,
        line_kind="narrow",
    )
    cfg = SpectralComponentConfig(
        use_lines=False,
        custom_components=(bal, additive),
        custom_line_components=(broad, narrow),
    )
    state = {
        f"custom:{bal.prefix}": {"tau_peak": np.log(2.0), "covering": 0.5},
        f"custom:{additive.prefix}": {"amplitude": 1.0},
        f"custom:{broad.prefix}": {"amplitude": 3.0},
        f"custom:{narrow.prefix}": {"amplitude": 5.0},
    }
    raw_custom = {
        bal.output_name: jnp.full_like(wave, np.log(2.0)),
        additive.output_name: jnp.ones_like(wave),
        broad.output_name: jnp.full_like(wave, 3.0),
        narrow.output_name: jnp.full_like(wave, 5.0),
    }
    result = _apply_bal_absorption(
        wave,
        raw_custom,
        state,
        cfg,
        line_broad=jnp.full_like(wave, 2.0),
        line_narrow=jnp.full_like(wave, 4.0),
        feii=jnp.full_like(wave, 6.0),
        balmer=jnp.full_like(wave, 8.0),
        bal_continuum_mjy=jnp.full_like(wave, 10.0),
    )

    np.testing.assert_allclose(result["bal_transmission"], 0.75)
    np.testing.assert_allclose(result["line_broad"], (2.0 + 3.0) * 0.75)
    np.testing.assert_allclose(result["line_narrow"], 4.0 + 5.0)
    np.testing.assert_allclose(result["feii"], 6.0 * 0.75)
    np.testing.assert_allclose(result["balmer"], 8.0 * 0.75)
    np.testing.assert_allclose(result["custom"]["additive"], 0.75)
    np.testing.assert_allclose(result["custom"]["custom_narrow"], 5.0)
    # Host and torus are part of the external continuum but absent from the
    # compact ``bal_continuum_mjy`` reference, so this decrement cannot touch them.
    np.testing.assert_allclose(result["custom_continuum"], 0.75 - 2.5)


def test_bal_decrement_matches_variable_broad_features_and_tilt():
    wave = np.linspace(4000.0, 8000.0, 17)
    broad = make_custom_line_component(
        "broad", {"amplitude": dist.Delta(2.0)}, _constant_custom_component, line_kind="broad",
    )
    narrow = make_custom_line_component(
        "narrow", {"amplitude": dist.Delta(1.0)}, _constant_custom_component, line_kind="narrow",
    )
    cfg = SpectralComponentConfig(
        use_lines=False,
        multiplicative_tilt=True,
        custom_components=(_fixed_bal_component("trough", np.log(2.0), 0.5),),
        custom_line_components=(broad, narrow),
    )
    with seed(rng_seed=0), substitute(data={"spectral_continuum_tilt": 0.2}):
        result = evaluate_joint_spectral_components(
            wave, 1.5, np.ones_like(wave), config=cfg, variability_factors={"line_broad": 1.5},
        )
    calibration = (wave / np.median(wave)) ** 0.2
    unabsorbed = calibration * (1.0 + 1.5 * 2.0 + 1.0)
    np.testing.assert_allclose(result["line_narrow"], calibration)
    np.testing.assert_allclose(result["bal_decrement"], result["total"] - unabsorbed)
    np.testing.assert_allclose(result["custom"]["trough"], result["bal_decrement"])


def test_joint_default_bal_components_use_one_shared_physical_site_set():
    components = build_default_bal_components(np.ones(3))
    tr = trace(seed(evaluate_joint_spectral_components, jax.random.PRNGKey(103))).get_trace(
        wave_obs=np.linspace(1100.0, 1650.0, 64),
        redshift=0.0,
        continuum_mjy=np.ones(64),
        config=SpectralComponentConfig(use_lines=False, custom_components=components),
    )

    for name in (
        "spectral_custom_bal_v_out",
        "spectral_custom_bal_tau_peak",
        "spectral_custom_bal_covering",
        "spectral_custom_bal_fwhm_kms",
    ):
        assert name in tr
        assert tr[name]["type"] == "sample"
    for transition in ("nv", "siiv", "civ"):
        assert f"spectral_custom_bal_{transition}_shape_power" in tr
        assert f"spectral_custom_bal_{transition}_v_out" not in tr
        assert f"spectral_custom_bal_{transition}_tau_peak" not in tr
        assert f"spectral_custom_bal_{transition}_covering" not in tr
        assert f"spectral_custom_bal_{transition}_fwhm_kms" not in tr


def test_evaluate_joint_spectral_components_uses_external_continuum():
    wave_obs = np.linspace(4500.0, 7500.0, 64)
    continuum = np.full_like(wave_obs, 2.0)

    tr = trace(seed(evaluate_joint_spectral_components, jax.random.PRNGKey(3))).get_trace(
        wave_obs=wave_obs,
        redshift=0.1,
        continuum_mjy=continuum,
        config=SpectralComponentConfig(
            use_lines=False,
            use_feii=False,
            use_balmer_continuum=False,
            multiplicative_tilt=False,
        ),
    )

    assert np.allclose(np.asarray(tr["spectral_total_model"]["value"]), continuum)
    assert np.allclose(np.asarray(tr["spectral_line_model"]["value"]), 0.0)


def test_joint_custom_components_are_sampled_once_and_can_be_rerendered():
    wave_obs = np.linspace(4000.0, 8000.0, 32)
    continuum = np.ones_like(wave_obs)
    custom = make_custom_component(
        "extra continuum",
        {"amplitude": dist.Delta(0.5)},
        _constant_custom_component,
        metadata={"scale": 2.0},
    )
    custom_line = make_custom_line_component(
        "extra narrow line",
        {"amplitude": dist.Delta(0.25)},
        _constant_custom_component,
        line_kind="narrow",
    )
    cfg = SpectralComponentConfig(
        use_lines=False,
        custom_components=(custom,),
        custom_line_components=(custom_line,),
    )

    result = seed(evaluate_joint_spectral_components, jax.random.PRNGKey(31))(
        wave_obs=wave_obs,
        redshift=0.2,
        continuum_mjy=continuum,
        config=cfg,
    )
    rerendered = render_joint_feature_state(
        np.linspace(5000.0, 6000.0, 7),
        0.2,
        result["state"],
        config=cfg,
    )

    assert np.allclose(np.asarray(result["custom_continuum"]), 1.0)
    assert np.allclose(np.asarray(result["line_narrow"]), 0.25)
    assert np.allclose(np.asarray(result["total"]), 2.25)
    assert np.allclose(np.asarray(rerendered["custom_continuum"]), 1.0)
    assert np.allclose(np.asarray(rerendered["line_narrow"]), 0.25)


def test_evaluate_joint_spectral_components_adds_line_sites():
    wave_obs = np.linspace(4500.0, 7500.0, 64)
    continuum = np.full_like(wave_obs, 2.0)

    tr = trace(seed(evaluate_joint_spectral_components, jax.random.PRNGKey(4))).get_trace(
        wave_obs=wave_obs,
        redshift=0.1,
        continuum_mjy=continuum,
        config=SpectralComponentConfig(
            use_lines=True,
            use_feii=False,
            use_balmer_continuum=False,
            line_centers_rest=(4861.33,),
            line_names=("Hbeta",),
            broad_line_names=("Hbeta",),
        ),
    )

    assert "spectral_line_amp_Hbeta" in tr
    assert "spectral_line_fwhm_Hbeta" in tr
    assert "spectral_line_velocity_Hbeta" in tr
    assert np.asarray(tr["spectral_total_model"]["value"]).shape == wave_obs.shape


def test_joint_feature_amplitudes_can_use_observed_spectrum_coordinates():
    wave_obs = np.linspace(3000.0, 7000.0, 128)
    template_wave = np.linspace(2000.0, 8000.0, 256)
    template_flux = np.ones_like(template_wave)
    cfg = SpectralComponentConfig(
        use_lines=True,
        tied_lines=False,
        line_centers_rest=(4861.33,),
        line_names=("Hbeta",),
        broad_line_names=("Hbeta",),
        use_feii=True,
        use_balmer_continuum=True,
        broadening_convolution="direct",
    )
    params = {
        "spectral_line_amp_Hbeta": 0.2,
        "spectral_line_fwhm_Hbeta": 3000.0,
        "spectral_line_velocity_Hbeta": 0.0,
        "spectral_feii_norm": 0.1,
        "spectral_feii_fwhm": 1000.0,
        "spectral_feii_shift": 0.0,
        "spectral_balmer_norm": 0.1,
        "spectral_balmer_tau": 1.0,
        "spectral_balmer_vel": 3000.0,
    }

    def evaluate(scale):
        fn = substitute(
            seed(evaluate_joint_spectral_components, jax.random.PRNGKey(17)),
            data=params,
        )
        return fn(
            wave_obs=wave_obs,
            redshift=0.0,
            continuum_mjy=np.zeros_like(wave_obs),
            config=cfg,
            feii_template_wave_rest=template_wave,
            feii_template_flux=template_flux,
            feature_amplitude_scale=scale,
        )

    unit = evaluate(1.0)
    doubled = evaluate(2.0)
    for name in ("lines", "feii", "balmer"):
        np.testing.assert_allclose(
            np.asarray(doubled[name]),
            0.5 * np.asarray(unit[name]),
            rtol=1e-10,
            atol=1e-12,
        )


def test_joint_feii_balmer_sites_advertise_nuts_standardization_only():
    wave_obs = np.linspace(3000.0, 7000.0, 32)
    template_wave = np.linspace(2000.0, 8000.0, 64)
    tr = trace(
        seed(evaluate_joint_spectral_components, jax.random.PRNGKey(18))
    ).get_trace(
        wave_obs=wave_obs,
        redshift=0.0,
        continuum_mjy=np.ones_like(wave_obs),
        config=SpectralComponentConfig(
            use_lines=False,
            use_feii=True,
            use_balmer_continuum=True,
            broadening_convolution="direct",
        ),
        feii_template_wave_rest=template_wave,
        feii_template_flux=np.ones_like(template_wave),
    )
    expected = {
        "spectral_feii_norm",
        "spectral_feii_fwhm",
        "spectral_feii_shift",
        "spectral_feii_log_op_over_uv",
        "spectral_balmer_norm",
        "spectral_balmer_tau",
        "spectral_balmer_vel",
        # Without lines the series is tied to the Balmer continuum; its scale
        # is sampled whenever the Balmer continuum is.
        "spectral_balmer_series_scale",
    }
    advertised = {
        name
        for name, site in tr.items()
        if NORMAL_LOGNORMAL_STANDARDIZATION in (site.get("infer") or {})
    }

    assert advertised == expected
    for name in expected:
        assert tr[name]["type"] == "sample"
        assert (
            tr[name]["infer"][NORMAL_LOGNORMAL_STANDARDIZATION][
                "auxiliary_name"
            ]
            == f"{name}_std"
        )


def test_evaluate_joint_spectral_components_uses_default_tied_lines():
    wave_obs = np.linspace(4700.0, 5100.0, 96)
    continuum = np.full_like(wave_obs, 2.0)

    tr = trace(seed(evaluate_joint_spectral_components, jax.random.PRNGKey(5))).get_trace(
        wave_obs=wave_obs,
        redshift=0.0,
        continuum_mjy=continuum,
        config=SpectralComponentConfig(
            use_lines=True,
            tied_lines=True,
            use_feii=False,
            use_balmer_continuum=False,
            line_flux_scale_mjy=2.0,
        ),
    )

    assert "spectral_line_dmu_independent_group_std" in tr
    assert "spectral_line_log_fwhm_delta_group_std" in tr
    assert "spectral_line_amp_group" in tr
    assert tr["spectral_line_dmu_group"]["type"] == "deterministic"
    assert tr["spectral_line_sig_group"]["type"] == "deterministic"
    assert tr["spectral_line_amp_group"]["type"] == "deterministic"
    assert any(
        name.startswith("spectral_line_amp_") and name != "spectral_line_amp_group"
        for name in tr
    )
    assert "spectral_line_amp_per_component" in tr
    assert "spectral_line_model_broad" in tr
    assert "spectral_line_model_narrow" in tr
    assert np.asarray(tr["spectral_total_model"]["value"]).shape == wave_obs.shape


def test_joint_feature_state_renders_same_tied_lines_on_another_grid():
    wave_obs = np.linspace(4700.0, 5100.0, 96)
    cfg = SpectralComponentConfig(
        use_lines=True,
        tied_lines=True,
        use_feii=False,
        use_balmer_continuum=False,
        line_flux_scale_mjy=2.0,
    )
    fn = seed(evaluate_joint_spectral_components, jax.random.PRNGKey(15))
    result = fn(
        wave_obs=wave_obs,
        redshift=0.0,
        continuum_mjy=np.zeros_like(wave_obs),
        config=cfg,
    )

    rendered = render_joint_feature_state(wave_obs, 0.0, result["state"], config=cfg)

    np.testing.assert_allclose(np.asarray(rendered["lines"]), np.asarray(result["lines"]), rtol=1e-12, atol=1e-12)
    assert set(("line_amp_per_component", "line_mu_per_component", "line_sig_per_component", "line_broad_mask_per_component")) <= set(result["state"])


def test_evaluate_joint_spectral_components_filters_tied_lines_to_coverage():
    wave_obs = np.linspace(4850.0, 5010.0, 64)
    continuum = np.full_like(wave_obs, 1.0)
    line_table = [
        {
            "lambda": 4862.68,
            "linename": "Hb",
            "compname": "Hb",
            "inisca": 0.1,
            "minsca": 1.0e-4,
            "maxsca": 1.0,
            "inisig": 1.0e-3,
            "minsig": 1.0e-4,
            "maxsig": 1.0e-2,
            "voff": 0.01,
            "vindex": 0,
            "windex": 0,
            "findex": 0,
            "fvalue": 1.0,
        },
        {
            "lambda": 6564.61,
            "linename": "Ha",
            "compname": "Ha",
            "inisca": 0.1,
            "minsca": 1.0e-4,
            "maxsca": 1.0,
            "inisig": 1.0e-3,
            "minsig": 1.0e-4,
            "maxsig": 1.0e-2,
            "voff": 0.01,
            "vindex": 0,
            "windex": 0,
            "findex": 0,
            "fvalue": 1.0,
        },
    ]

    tr = trace(seed(evaluate_joint_spectral_components, jax.random.PRNGKey(8))).get_trace(
        wave_obs=wave_obs,
        redshift=0.0,
        continuum_mjy=continuum,
        config=SpectralComponentConfig(
            use_lines=True,
            tied_lines=True,
            use_feii=False,
            use_balmer_continuum=False,
            line_table=line_table,
            line_coverage_rest=(4800.0, 5050.0),
        ),
    )

    assert np.asarray(tr["spectral_line_amp_per_component"]["value"]).shape == (1,)


def test_evaluate_joint_spectral_components_accepts_prior_config_object_as_line_prior_config():
    wave_obs = np.linspace(4700.0, 5100.0, 96)
    continuum = np.full_like(wave_obs, 2.0)
    prior_config = build_default_prior_config(
        continuum,
        include_elg_narrow_lines=False,
        include_high_ionization_lines=False,
    )

    tr = trace(seed(evaluate_joint_spectral_components, jax.random.PRNGKey(6))).get_trace(
        wave_obs=wave_obs,
        redshift=0.0,
        continuum_mjy=continuum,
        config=SpectralComponentConfig(
            use_lines=True,
            tied_lines=True,
            use_feii=False,
            use_balmer_continuum=False,
            line_prior_config=prior_config,
        ),
    )

    assert "spectral_line_dmu_independent_group_std" in tr
    assert tr["spectral_line_dmu_group"]["type"] == "deterministic"
    assert "spectral_line_amp_per_component" in tr
    assert np.asarray(tr["spectral_total_model"]["value"]).shape == wave_obs.shape


def test_evaluate_joint_spectral_components_reports_fixed_narrow_line_controls():
    wave_obs = np.linspace(4990.0, 5010.0, 96)
    continuum = np.full_like(wave_obs, 1.0)

    tr = trace(seed(evaluate_joint_spectral_components, jax.random.PRNGKey(6))).get_trace(
        wave_obs=wave_obs,
        redshift=0.0,
        continuum_mjy=continuum,
        config=SpectralComponentConfig(
            use_lines=True,
            tied_lines=False,
            use_feii=False,
            use_balmer_continuum=False,
            line_centers_rest=(5000.0,),
            line_names=("OIII5007c",),
            fixed_narrow_fwhm_kms=321.0,
            fixed_narrow_amp_scale=2.5,
        ),
    )

    assert tr["spectral_line_narrow_fwhm_kms"]["value"] == 321.0
    assert tr["spectral_line_narrow_amp_scale"]["value"] == 2.5
    assert np.nanmax(np.asarray(tr["spectral_line_model_narrow"]["value"])) > 0.0


def test_evaluate_joint_spectral_components_converts_feii_template_to_fnu_shape():
    wave_obs = np.array([2000.0, 3000.0, 4000.0])
    continuum = np.zeros_like(wave_obs)
    template_wave = np.array([1000.0, 5000.0])
    template_flux = np.ones_like(template_wave)
    fn = substitute(
        seed(evaluate_joint_spectral_components, jax.random.PRNGKey(7)),
        data={
            "spectral_feii_norm": 1.0,
            "spectral_feii_fwhm": 1.0,
            "spectral_feii_shift": 0.0,
            # Keep the template's optical-to-UV ratio so the flat template stays flat.
            "spectral_feii_log_op_over_uv": 0.0,
        },
    )

    tr = trace(fn).get_trace(
        wave_obs=wave_obs,
        redshift=0.0,
        continuum_mjy=continuum,
        config=SpectralComponentConfig(
            use_lines=False,
            use_feii=True,
            use_balmer_continuum=False,
            feii_fnu_pivot_rest=3000.0,
        ),
        feii_template_wave_rest=template_wave,
        feii_template_flux=template_flux,
    )
    feii = np.asarray(tr["spectral_feii_model"]["value"])

    assert feii[2] / feii[0] > 3.9
    assert np.isclose(feii[1] / feii[0], (3000.0 / 2000.0) ** 2, rtol=0.05)


def test_feii_template_arrays_can_be_traced_under_jit():
    wave_obs = np.linspace(2000.0, 4000.0, 32)
    template_wave = np.linspace(1000.0, 5000.0, 64)
    template_flux = np.ones_like(template_wave)
    cfg = SpectralComponentConfig(
        use_lines=False,
        use_feii=True,
        use_balmer_continuum=False,
        broadening_convolution="direct",
        feii_fnu_pivot_rest=3000.0,
    )

    def render(twave, tflux):
        fn = substitute(
            seed(evaluate_joint_spectral_components, jax.random.PRNGKey(21)),
            data={"spectral_feii_norm": 1.0, "spectral_feii_fwhm": 1000.0, "spectral_feii_shift": 0.0},
        )
        return fn(
            wave_obs=wave_obs,
            redshift=0.0,
            continuum_mjy=np.zeros_like(wave_obs),
            config=cfg,
            feii_template_wave_rest=twave,
            feii_template_flux=tflux,
        )["feii"]

    result = jax.jit(render)(template_wave, template_flux)

    assert np.asarray(result).shape == wave_obs.shape
    assert np.all(np.isfinite(np.asarray(result)))


def test_standardized_line_amplitudes_match_per_complex_transform():
    # The standardized amplitudes are transformed in one vectorized call; each complex
    # must get exactly what its own truncated-normal transform would give.
    from jaxsedfit.spectral.components import _component_prior_config, build_joint_tied_line_meta
    from jaxsedfit.spectral.model import AMPLITUDE_FLOOR, _sample_line_amplitudes
    from jaxsedfit.spectral.api import SpectralComponentConfig

    cfg = SpectralComponentConfig()
    meta = build_joint_tied_line_meta(cfg)
    prior = {**_component_prior_config(cfg), "standardize_active_priors": True, "line_extra_amp_scale_mult": 0.5}
    complexes = [group for group in meta["amp_complex_groups"] if len(group["fgroup_ids"])]
    assert len(complexes) > 3
    tr = trace(seed(_sample_line_amplitudes, jax.random.PRNGKey(3))).get_trace(meta, prior, None)
    amp_group = np.asarray(tr["line_amp_group"]["value"])

    amp_min = np.clip(np.asarray(meta["amp_min_group"]), AMPLITUDE_FLOOR, None)
    amp_max = np.clip(np.asarray(meta["amp_max_group"]), AMPLITUDE_FLOOR, None)
    amp_init = np.clip(np.asarray(meta["amp_init_group"]), AMPLITUDE_FLOOR, None)
    reference = np.asarray(meta["extra_amp_reference_group"])
    for group in complexes:
        ids = np.asarray(group["fgroup_ids"])
        eps = tr[f"line_amp_{group['site_label']}_std"]["value"]
        is_extra = reference[ids] >= 0
        scale = np.where(
            is_extra,
            prior["line_extra_amp_scale_mult"] * amp_init[np.maximum(reference[ids], 0)],
            prior["line_amp_scale_mult"] * (amp_max[ids] - amp_min[ids]),
        )
        expected = dist.TruncatedNormal(
            loc=np.where(is_extra, amp_min[ids], amp_init[ids]),
            scale=np.maximum(scale, AMPLITUDE_FLOOR),
            low=amp_min[ids],
            high=amp_max[ids],
        ).icdf(dist.Normal(0.0, 1.0).cdf(eps))
        np.testing.assert_allclose(amp_group[ids], expected, rtol=1e-12)


def test_joint_feii_optical_to_uv_ratio_scales_only_optical_piece():
    # A template with separated UV and optical blocks, so broadening never
    # mixes the two pieces across the 3600 Angstrom split.
    template_wave = np.linspace(2000.0, 6000.0, 801)
    template_flux = np.where((template_wave > 2600.0) & (template_wave < 3000.0), 1.0, 0.0)
    template_flux += np.where((template_wave > 4400.0) & (template_wave < 4800.0), 0.5, 0.0)
    wave_obs = np.linspace(2200.0, 5800.0, 400)
    config = SpectralComponentConfig(use_lines=False, use_feii=True, broadening_convolution="direct")

    def feii_model(log_ratio):
        values = {
            "spectral_feii_norm": 1.0,
            "spectral_feii_fwhm": 2000.0,
            "spectral_feii_shift": 0.0,
            "spectral_feii_log_op_over_uv": log_ratio,
        }
        tr = trace(
            substitute(seed(evaluate_joint_spectral_components, jax.random.PRNGKey(0)), data=values)
        ).get_trace(
            wave_obs=wave_obs,
            redshift=0.0,
            continuum_mjy=np.zeros_like(wave_obs),
            config=config,
            feii_template_wave_rest=template_wave,
            feii_template_flux=template_flux,
        )
        return np.asarray(tr["spectral_feii_model"]["value"])

    base = feii_model(0.0)
    scaled = feii_model(np.log(3.0))
    uv = wave_obs < 3400.0
    optical = (wave_obs > 4500.0) & (wave_obs < 4700.0)

    np.testing.assert_allclose(scaled[uv], base[uv], rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(scaled[optical], 3.0 * base[optical], rtol=1e-10)

    state = {"feii_norm": 1.0, "feii_fwhm": 2000.0, "feii_shift": 0.0, "feii_log_op_over_uv": np.log(3.0)}
    rendered = render_joint_feature_state(
        wave_obs,
        0.0,
        state,
        config=config,
        feii_template_wave_rest=template_wave,
        feii_template_flux=template_flux,
    )
    np.testing.assert_allclose(np.asarray(rendered["feii"]), scaled, rtol=1e-10, atol=1e-14)


def test_zero_scale_placeholder_prior_is_replaced_by_flux_scaled_default():
    import numpy as np
    import numpyro.distributions as dist

    from jaxsedfit.spectral.custom_components import (
        custom_component_param_site,
        inject_default_custom_component_priors,
        make_custom_component,
    )

    comp = make_custom_component(
        name="Blue Tilt",
        parameter_priors={"c0": {"dist": "Normal", "loc": 0.0, "scale": 0.0}},
        evaluate=lambda wave, params, metadata: params["c0"] * wave * 0.0,
    )
    cfg = inject_default_custom_component_priors({}, np.full(10, 2.0), [comp])
    prior = cfg[custom_component_param_site(comp, "c0")]
    assert isinstance(prior, dist.Normal)
    np.testing.assert_allclose(float(prior.scale), 0.2 * 2.0)
