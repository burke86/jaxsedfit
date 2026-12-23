import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest

from jaxsedfit.fitting.refinement import LaplaceRefiner, _scaled_gradient


def test_scaled_gradient_is_offset_in_posterior_widths():
    # A gradient of 3 is 3e-5 widths for curvature 1e10, but 1.5 widths for curvature 4.
    scaled = _scaled_gradient(np.array([3., 3.]), np.array([4., 1e10]), np.eye(2))
    np.testing.assert_allclose(scaled, [1.5, 3e-5])


def _stiff(curvature=1e12):
    x = numpyro.sample("x", dist.Normal(0., 1.))
    y = numpyro.sample("y", dist.Normal(0., 1.))
    numpyro.factor("stiff", -.5 * curvature * (y - jnp.sin(x) - .3) ** 2)


def test_stiff_curved_valley_is_certified():
    point, value, report, (_, h) = LaplaceRefiner(_stiff).refine({"x": 1.5, "y": -1.})
    assert report["certified"], report
    x = float(point["x"])
    assert float(point["y"]) == pytest.approx(np.sin(x) + .3, abs=1e-5)
    # The mode solves x + (sin x + .3) cos x = 0.
    assert x == pytest.approx(-.149436, abs=1e-5)
    assert np.linalg.eigvalsh(h)[-1] > 1e11


def _double_well():
    x = numpyro.sample("x", dist.Normal(0., 10.))
    numpyro.sample("y", dist.Normal(0., 1.))
    numpyro.factor("wells", -(x**2 - 4.) ** 2)


def _evaluators(refiner):
    vg, hess = refiner.vg, refiner.hessian
    return (lambda x: (float(vg(jnp.asarray(x))[0]), np.asarray(vg(jnp.asarray(x))[1], dtype=float)),
            lambda x: np.asarray(hess(jnp.asarray(x)), dtype=float))


def test_newton_leaves_a_stationary_saddle():
    refiner = LaplaceRefiner(_double_well)
    refiner.refine({"x": 1., "y": .5})
    x, count = refiner._newton(np.zeros(2), *_evaluators(refiner))
    assert abs(x[0]) == pytest.approx(2., abs=1e-2)
    assert x[1] == pytest.approx(0., abs=1e-4)
    assert count < 30


def test_saddle_start_is_not_certified_as_a_mode():
    point, _, report, _ = LaplaceRefiner(_double_well).refine({"x": 0., "y": 0.})
    assert report["certified"] and abs(float(point["x"])) == pytest.approx(2., abs=1e-2)


def test_newton_stops_when_no_step_helps():
    calls = []

    def evaluate(x):
        calls.append(1)
        return (0. if len(calls) == 1 else 1.), np.ones(1)

    x, count = LaplaceRefiner._newton(np.zeros(1), evaluate, lambda x: np.eye(1))
    assert x[0] == 0. and count < 30


def test_wall_of_a_curved_valley_is_not_certified():
    # Off the valley floor the large gradient inflates the curvature along it and
    # hides the slope: one local check would accept this point, 1.5 above the mode.
    refiner = LaplaceRefiner(lambda: _stiff(1e12))
    refiner.refine({"x": 0., "y": .3})
    evaluate, curvature = _evaluators(refiner)
    x = np.array([1.236, np.sin(1.236) + .3 + 7e-9])
    w, u = np.linalg.eigh(curvature(x))
    assert w[0] > 1e3
    assert 0.5 * np.sum(_scaled_gradient(evaluate(x)[1], w, u) ** 2) < .001
    assert not refiner._check(x, evaluate, curvature)[3]["certified"]
    x, _ = refiner._newton(x, evaluate, curvature)
    assert refiner._check(x, evaluate, curvature)[3]["certified"]
    assert x[0] == pytest.approx(-.149436, abs=1e-5)
