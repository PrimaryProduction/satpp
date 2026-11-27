"""All subpackages import, and models use the shared relationships, not copies."""
import importlib

import numpy as np

SUBPACKAGES = ["astronomy", "light", "optics", "chlorophyll", "physiology", "models",
               "diagnostics", "hybrid"]


def test_subpackages_import():
    for name in SUBPACKAGES:
        importlib.import_module(f"satpp.{name}")


def test_shared_relationships_are_shared():
    from satpp.astronomy import solar
    from satpp.models import abpm, arrigo08, belanger13, cafe, cbpm, goci_abpm
    from satpp.optics import attenuation
    from satpp.physiology import photoacclimation
    assert cafe.kd_lee2005 is attenuation.kd_lee2005
    assert cbpm.austin_petzold_1986 is attenuation.austin_petzold_1986
    assert arrigo08.ek_prime is photoacclimation.ek_prime is belanger13.ek_prime
    assert abpm.mean_daylight_zenith_deg is solar.mean_daylight_zenith_deg
    assert goci_abpm.solar_zenith_deg is solar.solar_zenith_deg


def test_case1_inputs_match_bricaud_normalisation():
    from satpp.optics.case1 import giop_inputs
    from satpp.optics.phytoplankton import bricaud_astar
    chl = 0.5
    aph443 = giop_inputs(chl)["aph_443"]
    np.testing.assert_allclose(aph443, 0.03711 * chl ** 0.61479)
    assert bricaud_astar(chl).shape == (31,)
