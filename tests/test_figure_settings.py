"""The shared colour scales: defaults, overrides and contour levels."""
import matplotlib
import numpy as np

matplotlib.use("Agg")

from matplotlib.colors import LogNorm  # noqa: E402

from satpp.figure_settings import (  # noqa: E402
    ABSORPTION,
    ATTENUATION,
    IRRADIANCE,
    PRODUCTION,
    decade_limits,
)


def test_defaults_and_overrides():
    assert ABSORPTION.limits() == (1e-4, 1e-1)
    assert ABSORPTION.limits(vmax=1.0) == (1e-4, 1.0)
    norm = IRRADIANCE.norm()
    assert isinstance(norm, LogNorm) and (norm.vmin, norm.vmax) == (1e-6, 1e-2)
    assert ATTENUATION.kwargs()["cmap"] == "cividis"


def test_limits_from_data():
    assert PRODUCTION.limits(data=[0.5, np.nan, 3.0]) == (0.0, 3.0)
    assert decade_limits([1e-9, 0.0148]) == dict(vmin=1e-5, vmax=1e-1)


def test_levels_end_exactly_on_the_limits():
    for lo, hi in [(1e-5, 1e-1), (3e-7, 0.02)]:
        lv = IRRADIANCE.levels(40, lo, hi)
        assert lv[0] == lo and lv[-1] == hi
    np.testing.assert_allclose(ABSORPTION.ticks(), [1e-4, 1e-3, 1e-2, 1e-1])
    assert ATTENUATION.ticks() is None
