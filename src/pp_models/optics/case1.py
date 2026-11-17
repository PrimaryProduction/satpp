"""
Case-1 water: inherent optical properties derived from Chl alone.

iops         spectral a and bb from Chl (Bricaud aph, CDOM+detritus tied to aph(440),
             Morel & Maritorena-style particle backscatter, Pope & Fry water, ZHH09 seawater)
giop_inputs  aph(443), adg(443), bbp(443) and the bbp slope that GIOP-type models expect,
             derived from Chl with the PSM case-1 relations (so PSM and the IOP models see
             the same water)
kd           spectral Kd from `iops` with Lee et al. (2005)
"""
import numpy as np

from .attenuation import kd_lee2005
from .phytoplankton import A_BRICAUD, E_BRICAUD, WAVELENGTHS_10NM, bricaud_astar
from .water import SALINITY, aw_10nm, betasw_ZHH2009

WAVELENGTHS = WAVELENGTHS_10NM


def iops(chl, wavelengths=WAVELENGTHS, yellow_substance=0.3, sst=20.0):
    """Case-1 IOPs from Chl: Bricaud aph, CDOM+detritus as a fraction of aph(440) with slope
    0.014, and Morel & Maritorena (2001)-style particle backscatter."""
    wl = np.asarray(wavelengths, float)
    chl = np.asarray(chl, float)
    aph = chl[..., None] * bricaud_astar(chl, wl)
    aph440 = chl * np.interp(440, WAVELENGTHS_10NM, A_BRICAUD) * chl ** (
        np.interp(440, WAVELENGTHS_10NM, E_BRICAUD) - 1)
    adg = yellow_substance * aph440[..., None] * np.exp(-0.014 * (wl - 440))
    bbtilde = 0.002 + 0.01 * (0.5 - 0.25 * np.log10(np.maximum(chl, 1e-3)))
    bbp = 0.416 * chl[..., None] ** 0.766 * bbtilde[..., None] * (550 / wl)
    aw = aw_10nm(wl)
    bbw = betasw_ZHH2009(wl, SALINITY, sst) / 2
    return dict(aw=aw, aph=aph, adg=adg, a=aw + aph + adg, bbw=bbw, bbp=bbp, bb=bbw + bbp)


def giop_inputs(chl, yellow_substance=0.3):
    """GIOP-style inputs (aph_443, adg_443, bbp_443, bbp_s) from Chl. aph443 follows the
    CAFE/Bricaud normalisation; backscatter follows the PSM case-1 relations."""
    aph443 = 0.03711 * chl ** 0.61479
    adg443 = yellow_substance * aph443 * np.exp(-0.014 * 3)
    power = -np.log10(chl)
    bbtilda = np.clip((0.78 + 0.42 * power) * 0.01, 0.0005, 0.01)
    bbp443 = 0.407 * chl ** 0.795 * (660 / 443) ** power * bbtilda
    return dict(aph_443=aph443, adg_443=adg443, bbp_443=bbp443, bbp_s=max(power, 0.0))


def kd(chl, cosz_w, wavelengths=WAVELENGTHS, sst=20.0):
    """Spectral Kd [m-1] for Case-1 water: Lee et al. (2005) with the in-water zenith angle."""
    iop = iops(chl, wavelengths, sst=sst)
    zen = np.rad2deg(np.arccos(np.clip(cosz_w, 1e-3, 1)))
    return kd_lee2005(iop["a"], iop["bb"], zen)
