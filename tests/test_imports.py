"""All subpackages import, and models use the shared relationships, not copies."""
import importlib
import inspect

import numpy as np

SUBPACKAGES = ["astronomy", "light", "optics", "chlorophyll", "physiology", "models",
               "diagnostics", "hybrid"]


def test_subpackages_import():
    for name in SUBPACKAGES:
        importlib.import_module(f"satpp.{name}")


def model_module(name):
    return importlib.import_module(f"satpp.models.{name}")


def test_models_are_functions():
    import satpp.models
    for name in satpp.models.__all__:
        func = getattr(satpp.models, name)
        assert inspect.isfunction(func), name
        assert func.__module__.startswith("satpp.models."), name
    from satpp.models import eppley85, psm
    assert eppley85 is model_module("eppley85").eppley85
    assert psm is model_module("psm").daily


def test_shared_relationships_are_shared():
    from satpp.astronomy import solar
    from satpp.optics import attenuation
    from satpp.physiology import photoacclimation
    assert model_module("cafe").kd_lee2005 is attenuation.kd_lee2005
    assert model_module("cbpm").austin_petzold_1986 is attenuation.austin_petzold_1986
    assert (model_module("arrigo08").ek_prime is photoacclimation.ek_prime
            is model_module("belanger13").ek_prime)
    assert (model_module("abpm").mean_daylight_zenith_deg
            is solar.mean_daylight_zenith_deg)
    assert model_module("goci_abpm").solar_zenith_deg is solar.solar_zenith_deg


def test_case1_inputs_match_bricaud_normalisation():
    from satpp.optics.case1 import giop_inputs
    from satpp.optics.phytoplankton import bricaud_astar
    chl = 0.5
    aph443 = giop_inputs(chl)["aph_443"]
    np.testing.assert_allclose(aph443, 0.03711 * chl ** 0.61479)
    assert bricaud_astar(chl).shape == (31,)
