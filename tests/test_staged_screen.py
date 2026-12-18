import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest

from jaxsedfit.config import InferenceConfig
from jaxsedfit.fitting.screen import screen


def test_screen():
    def model():
        x = numpyro.sample("x", dist.Uniform(0.0, 1.0))
        numpyro.sample("y", dist.Normal(x, 0.08), obs=0.24)

    assert InferenceConfig().map_screen_starts == 16
    with pytest.raises(ValueError):
        screen(model, 10, -1)
    a = screen(model, 10, 3)
    assert set(a) == {"x"}
    np.testing.assert_allclose(a["x"], 0.24, atol=1e-4)
    np.testing.assert_array_equal(a["x"], screen(model, 10, 3)["x"])
