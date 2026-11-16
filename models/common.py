"""
Small helpers shared by the models added in the catalogue round (morel91, arrigo08, marra03,
vgpm, drpp). They give every model the same Chl-driven water and the same day, so that
differences between models come from the models and not from the forcing.
"""
import numpy as np

from . import cafe

WAVELENGTHS = cafe.WAVELENGTHS          # 400:10:700 nm


def daylength_hours(lat, yd):
    """Day length [h] with the CAFE / OSU declination formula."""
    return float(cafe.daylength_days(lat, yd) * 24.0)


def solar_cosine(lat, yd, frac):
    """cos(solar zenith) at fractions `frac` (0..1) of the photoperiod, sunrise to sunset."""
    decl = cafe.declination_rad(yd)
    phi = np.deg2rad(lat)
    h0 = np.arccos(np.clip(-np.tan(phi) * np.tan(decl), -1, 1))
    h = -h0 + 2 * h0 * np.asarray(frac, float)
    return np.clip(np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(h), 0, 1)


def refracted_mu(cosz, n=1.341):
    """Cosine of the refracted (in-water) solar zenith angle."""
    sinz = np.sqrt(np.clip(1 - np.asarray(cosz, float) ** 2, 0, 1))
    return np.sqrt(1 - (sinz / n) ** 2)


def surface_spectrum(wavelengths=WAVELENGTHS):
    """Normalised PAR spectrum [nm-1], integrates to 1 (ASTM shape from cafe.py)."""
    s = np.interp(wavelengths, cafe.WAVELENGTHS, cafe.PAR_SPECTRUM)
    return s / np.trapezoid(s, wavelengths)


def bricaud_astar(chl, wavelengths=WAVELENGTHS):
    """Chl-specific phytoplankton absorption a*(l) [m2 (mg Chl)-1], Bricaud et al. (1998)."""
    A = np.interp(wavelengths, cafe.WAVELENGTHS, cafe.A_BRICAUD)
    E = np.interp(wavelengths, cafe.WAVELENGTHS, cafe.E_BRICAUD)
    return A * np.asarray(chl, float)[..., None] ** (E - 1)


def case1_iops(chl, wavelengths=WAVELENGTHS, yellow_substance=0.3, sst=20.0):
    """Case-1 IOPs from Chl: Bricaud aph, CDOM+detritus as a fraction of aph(440) with slope
    0.014, and Morel & Maritorena (2001)-style particle backscatter. Same water as hybrid.py."""
    wl = np.asarray(wavelengths, float)
    chl = np.asarray(chl, float)
    aph = chl[..., None] * bricaud_astar(chl, wl)
    aph440 = chl * np.interp(440, cafe.WAVELENGTHS, cafe.A_BRICAUD) * chl ** (
        np.interp(440, cafe.WAVELENGTHS, cafe.E_BRICAUD) - 1)
    adg = yellow_substance * aph440[..., None] * np.exp(-0.014 * (wl - 440))
    bbtilde = 0.002 + 0.01 * (0.5 - 0.25 * np.log10(np.maximum(chl, 1e-3)))
    bbp = 0.416 * chl[..., None] ** 0.766 * bbtilde[..., None] * (550 / wl)
    aw = np.interp(wl, cafe.WAVELENGTHS, cafe.AW)
    bbw = cafe.betasw_ZHH2009(wl, cafe.SALINITY, sst) / 2
    return dict(aw=aw, aph=aph, adg=adg, a=aw + aph + adg, bbw=bbw, bbp=bbp, bb=bbw + bbp)


def kd_case1(chl, cosz_w, wavelengths=WAVELENGTHS, sst=20.0):
    """Spectral Kd [m-1] for Case-1 water: Lee et al. (2005) with the solar zenith angle."""
    iop = case1_iops(chl, wavelengths, sst=sst)
    zen = np.rad2deg(np.arccos(np.clip(cosz_w, 1e-3, 1)))
    return cafe.kd_lee2005(iop["a"], iop["bb"], zen)
