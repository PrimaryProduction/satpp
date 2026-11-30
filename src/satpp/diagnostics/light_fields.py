"""
Noon underwater light fields as each model in this package computes them.

Every function returns a dict with
    label   model name
    optics  short description of how attenuation is computed
    z       depth [m]
    wl      wavelengths [nm], or None for broadband models
    aph     phytoplankton absorption a_ph(z, l) [m-1] (None where the model has none)
    kd      diffuse attenuation Kd(z, l) or K_PAR(z) [m-1]
    Ed      Ed(z, l) / PAR(0-) [nm-1] (None for broadband models)
    par     PAR(z) / PAR(0-)
    zeu     the model's own euphotic depth [m] where it defines one (else 1 % of par)

The surface light is normalised to PAR(0-) = 1 so that the fields of different models
can be compared. "Noon" is the middle of the photoperiod; AbPM and Zoffoli use the mean
daylight zenith angle, as the models do. Each function reproduces the attenuation code
of its model module, so any change there should be made here too.

Inputs follow the catalogue notebooks: surface Chl [mg m-3], SST, MLD, latitude,
yearday, GIOP-style IOPs (aph_443, adg_443, bbp_443, bbp_s) and Kd(490).
"""
import datetime as dt

import numpy as np

from .. import config
from ..astronomy import daylight
from ..astronomy.solar import daylength_hours, mean_daylight_zenith_deg, solar_cosine
from ..chlorophyll import profiles, uitz2006
from ..light import surface, underwater
from ..light.spectra import PAR_SPECTRUM, par_spectrum
from ..light.underwater import propagate, refracted_mu
from ..models import cafe, ma14
from ..models.abpm import WAVELENGTHS as abpm_WAVELENGTHS
from ..models.abpm import kd as abpm_kd
from ..models.arrigo08 import chl_profile as arrigo08_chl_profile
from ..models.arrigo08 import kd_spectrum
from ..models.balch92 import k_balch
from ..models.brewin17 import CHL_KC
from ..models.brewin17 import chl_profile as brewin17_chl_profile
from ..models.brewin17 import kpar as brewin17_kpar
from ..models.brewin17 import zeu as brewin17_zeu
from ..models.cafe import trapz_w
from ..models.cbpm import KW, LAMBDA, PAR_FRACTION, SURFACE_TRANSMISSION, E, X
from ..models.cbpm import cbpm2 as cbpm2_model
from ..models.dierssen00 import zeu_dierssen2000
from ..models.fox22 import kd_par
from ..models.globcolour import CHL_FLOOR
from ..models.globcolour import chl_profile as globcolour_chl_profile
from ..models.hoepffner94 import chl_profile as hoepffner94_chl_profile
from ..models.hoepffner94 import iops as hoepffner94_iops
from ..models.howard_yoder import kpar_nelson_smith
from ..models.ma14 import WAVELENGTHS as ma14_WAVELENGTHS
from ..models.marra03 import K_W, K_X, astar_total
from ..models.marra03 import chl_profile as marra03_chl_profile
from ..models.smyth05 import WAVELENGTHS as smyth05_WAVELENGTHS
from ..models.smyth05 import ed_shape
from ..models.smyth05 import iops as smyth05_iops
from ..models.smyth05 import kd as smyth05_kd
from ..models.wrm import WAVELENGTHS as wrm_WAVELENGTHS
from ..models.wrm import aph_relative, kd_from_kd490
from ..models.wrm import euphotic_depth as wrm_euphotic_depth
from ..optics import case1, water
from ..optics.attenuation import austin_petzold_1986, kd_lee2005, kdpar_morel2007
from ..optics.case1 import WAVELENGTHS
from ..optics.euphotic import zeu_morel_berthon1989, zeu_morel_maritorena2001
from ..optics.phytoplankton import (
    aph440_from_aph443,
    aph_spectrum_lee1998,
    bricaud_astar,
    calc_ac,
)
from ..optics.water import betasw_ZHH2009


def _finish(label, optics, z, wl, aph, kd, Ed, par, zeu=None):
    """Assemble a light-field dict and find the 1 % PAR depth if none is given.

    Parameters
    ----------
    label, optics : str
        Model name and a description of its optics.
    z : array_like
        Depths [m].
    wl : ndarray or None
        Wavelengths [nm].
    aph, kd, Ed : ndarray or None
        Phytoplankton absorption, attenuation and normalised irradiance.
    par : array_like
        PAR / PAR(0-).
    zeu : float, optional
        The model's own euphotic depth [m].

    Returns
    -------
    dict
        Light field.
    """
    par = np.asarray(par, float)
    if zeu is None:
        below = np.nonzero(par < 0.01)[0]
        zeu = float(z[below[0]]) if below.size else float(z[-1])
    return dict(label=label, optics=optics, z=np.asarray(z, float), wl=wl, aph=aph,
                kd=kd, Ed=Ed, par=par, zeu=float(zeu))


def _noon_mu(lat, yd):
    """Cosine of the noon zenith angle in air and in water.

    Parameters
    ----------
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.

    Returns
    -------
    cosz : float
        In air.
    mu : float
        In water.
    """
    cosz = float(solar_cosine(lat, yd, 0.5))
    return cosz, float(refracted_mu(cosz))


def _norm(Ed, wl):
    """Normalise a spectral field by its surface PAR.

    Parameters
    ----------
    Ed : ndarray, shape (nz, nl)
        Irradiance.
    wl : ndarray
        Wavelengths [nm].

    Returns
    -------
    ndarray
        Ed / PAR(0-) [nm-1].
    """
    return Ed / np.trapezoid(Ed[0], wl)


# -------------------------------------------------------------------------------
# spectral
def psm(chl, lat, yd, **_):
    """PSM: layer-by-layer optics from the Chl profile, direct and diffuse light.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    z, wl = config.depths, config.wavelengths
    cz = profiles.sinusodal_profile(chl)
    dtm = dt.datetime(2020, 1, 1, 12) + dt.timedelta(days=int(yd) - 1)
    irs = surface.instant(dtm, lat, 1.0, wavelengths=wl)
    zen = np.rad2deg(daylight.zenith(dtm, lat))
    irz = underwater.compute_profile(cz, zen, irs["direct"], irs["diffuse"],
                                     wavelengths=wl)
    Ed = _norm(irz["Iz"], wl)
    aph, _ = calc_ac(cz, wavelengths=wl)
    with np.errstate(divide="ignore", invalid="ignore"):
        kd = -np.gradient(np.log(np.maximum(irz["Iz"], 1e-300)), z, axis=0)
    return _finish("PSM",
                   "absorption + scattering per layer from the Chl profile "
                   "(Gaussian DCM)",
                   z, wl, aph, kd, Ed, np.trapezoid(Ed, wl, axis=1),
                   irz["euphotic_depth"])


def _case1(label, optics, cz, lat, yd, sst, dz):
    """Case-1 light field with Lee (2005) Kd through a Chl profile.

    Parameters
    ----------
    label, optics : str
        Model name and description.
    cz : ndarray
        Chl [mg m-3] on a regular grid.
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    sst : float
        Temperature [degrees C].
    dz : float
        Depth step [m].

    Returns
    -------
    dict
        Light field.
    """
    wl = WAVELENGTHS
    z = np.arange(cz.size) * dz
    _, mu = _noon_mu(lat, yd)
    kd = case1.kd(np.maximum(cz, 1e-4), mu, wl, sst)
    Ed = _norm(propagate(par_spectrum(wl), kd, dz), wl)
    aph = cz[:, None] * bricaud_astar(np.maximum(cz, 1e-4), wl)
    return _finish(label, optics, z, wl, aph, kd, Ed, np.trapezoid(Ed, wl, axis=1))


def smyth05_(chl, dz=0.5, zmax=250.0, **_):
    """Smyth et al. (2005): Lee 2005 Kd from the paper's IOPs, with Chl-linked CDOM.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    dz : float, optional
        Depth step [m]. Default 0.5.
    zmax : float, optional
        Deepest depth [m]. Default 250.
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    wl = smyth05_WAVELENGTHS
    z = np.arange(int(zmax / dz) + 1) * dz
    iop = smyth05_iops(chl, wl)
    k = smyth05_kd(chl, wl)
    Ed = ed_shape(wl) * np.exp(-np.outer(z, k))
    aph = np.broadcast_to(chl * iop["astar"], (z.size, wl.size))
    return _finish("Smyth 2005",
                   "Lee 2005 Kd from the Smyth 2005 IOPs, CDOM tied to Chl",
                   z, wl, aph, np.broadcast_to(k, (z.size, wl.size)), Ed,
                   np.trapezoid(Ed, wl, axis=1))


def morel91(chl, lat, yd, sst, dz=0.5, zmax=250.0, **_):
    """Morel (1991): Case-1 Kd from uniform Chl.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    sst : float
        Temperature [degrees C].
    dz : float, optional
        Depth step [m]. Default 0.5.
    zmax : float, optional
        Deepest depth [m]. Default 250.
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    cz = np.full(int(zmax / dz) + 1, float(chl))
    return _case1("Morel 1991", "Case-1 Lee 2005 Kd from Chl, uniform Chl", cz, lat, yd,
                  sst, dz)


def globcolour_(chl, lat, yd, sst, mld, dz=0.5, zmax=250.0, **_):
    """CMEMS / GlobColour: Case-1 Kd through the Uitz et al. (2006) Chl profile.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    sst : float
        Temperature [degrees C].
    mld : float
        Mixed-layer depth [m].
    dz : float, optional
        Depth step [m]. Default 0.5.
    zmax : float, optional
        Deepest depth [m]. Default 250.
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    z = np.arange(int(zmax / dz) + 1) * dz
    cz = globcolour_chl_profile(chl, mld, z)[0]
    return _case1("CMEMS GlobColour",
                  "Case-1 Lee 2005 Kd from the Uitz 2006 Chl profile",
                  np.maximum(cz, CHL_FLOOR), lat, yd, sst, dz)


def ondrusek01(chl, lat, yd, sst, dz=0.5, zmax=250.0, **_):
    """Ondrusek et al. (2001): Case-1 Kd from uniform Chl.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    sst : float
        Temperature [degrees C].
    dz : float, optional
        Depth step [m]. Default 0.5.
    zmax : float, optional
        Deepest depth [m]. Default 250.
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    cz = np.full(int(zmax / dz) + 1, float(chl))
    return _case1("Ondrusek 2001", "Case-1 Lee 2005 Kd from Chl, uniform Chl", cz, lat,
                  yd, sst, dz)


def uitz10(chl, lat, yd, sst, mld, dz=0.5, **_):
    """Uitz et al. (2010): Case-1 Kd through the Uitz (2006) Chl profile.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    sst : float
        Temperature [degrees C].
    mld : float
        Mixed-layer depth [m].
    dz : float, optional
        Depth step [m]. Default 0.5.
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    zeu0 = zeu_morel_maritorena2001(uitz2006.chl_zeu_stratified(chl))
    z = np.arange(0, 1.5 * max(zeu0, 1.0) + dz / 2, dz)
    prof, regime, zeu = uitz2006.class_profiles(chl, mld, z)
    z = np.arange(0, max(1.5 * zeu, 100.0) + dz / 2, dz)
    prof, regime, zeu = uitz2006.class_profiles(chl, mld, z)
    ctot = sum(prof.values())
    o = _case1("Uitz 2010", f"Case-1 Lee 2005 Kd from the Uitz {regime} Chl profile",
               ctot, lat, yd, sst, dz)
    o["zeu"] = float(zeu)
    return o


def belanger13(chl, lat, yd, sst, dz=0.5, zmax=250.0, **_):
    """Bélanger et al. (2013): Case-1 IOPs with one Lee (2005) Kd for the column.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    sst : float
        Temperature [degrees C].
    dz : float, optional
        Depth step [m]. Default 0.5.
    zmax : float, optional
        Deepest depth [m]. Default 250.
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    wl = WAVELENGTHS
    z = np.arange(0, zmax + dz / 2, dz)
    iop = case1.iops(chl, wl, sst=sst)
    _, mu = _noon_mu(lat, yd)
    zen = np.rad2deg(np.arccos(np.clip(mu, 1e-3, 1)))
    Kd = kd_lee2005(iop["a"], iop["bb"], zen)
    Ed = _norm(par_spectrum(wl) * np.exp(-np.outer(z, Kd)), wl)
    return _finish("Bélanger 2013", "Case-1 IOPs, Lee 2005 Kd constant with depth", z,
                   wl, np.broadcast_to(iop["aph"], (z.size, wl.size)),
                   np.broadcast_to(Kd, (z.size, wl.size)),
                   Ed, np.trapezoid(Ed, wl, axis=1))


def arrigo08(chl, lat, yd, sst, mld, dz=1.0, zmax=250.0, **_):
    """Arrigo et al. (2008): its own Kd, with Chl decaying below the MLD.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    sst : float
        Temperature [degrees C].
    mld : float
        Mixed-layer depth [m].
    dz : float, optional
        Depth step [m]. Default 1.
    zmax : float, optional
        Deepest depth [m]. Default 250.
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    wl = WAVELENGTHS
    z = np.arange(0, zmax + dz / 2, dz)
    cz = arrigo08_chl_profile(chl, z, mld)
    _, mu = _noon_mu(lat, yd)
    kd = kd_spectrum(cz, mu, wl, sst)
    Ed = _norm(propagate(par_spectrum(wl), kd, dz), wl)
    aph = cz[:, None] * bricaud_astar(cz, wl)
    return _finish("Arrigo 2008",
                   "Kd = (a + bb)/mu with Arrigo's detritus and CDOM terms, "
                   "Chl decaying below the MLD",
                   z, wl, aph, kd, Ed, np.trapezoid(Ed, wl, axis=1))


def arrigo98(chl, lat, yd, sst, dz=1.0, zmax=250.0, **_):
    """Arrigo et al. (1998): the Arrigo 2008 Kd with Chl uniform with depth.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    sst : float
        Temperature [degrees C].
    dz : float, optional
        Depth step [m]. Default 1.
    zmax : float, optional
        Deepest depth [m]. Default 250.
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    f = arrigo08(chl, lat, yd, sst, np.inf, dz, zmax)
    f["label"] = "Arrigo 1998"
    f["optics"] = "Kd = (a + bb)/mu with Arrigo's detritus and CDOM terms, uniform Chl"
    return f


def ma14_(aph_443, kd490, PAR, dz=0.5, zmax=250.0, **_):
    """Ma et al. (2014): Austin & Petzold Kd(l) from Kd(490), Lee 1998 a_ph.

    Parameters
    ----------
    aph_443 : float
        Phytoplankton absorption at 443 nm [m-1].
    kd490 : float
        Kd(490) [m-1].
    PAR : float
        Daily PAR [mol photons m-2 d-1], for the euphotic depth.
    dz : float, optional
        Depth step [m]. Default 0.5.
    zmax : float, optional
        Deepest depth [m]. Default 250.
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    wl = ma14_WAVELENGTHS
    z = np.arange(0, zmax + dz / 2, dz)
    aph = aph_spectrum_lee1998(aph_443, wl)
    Kd = austin_petzold_1986(wl, kd490)
    Ed = _norm(par_spectrum(wl) * np.exp(-np.outer(z, Kd)), wl)
    zeu = ma14(PAR, aph_443, kd490, full_output=True)["zeu"]
    return _finish("Ma 2014", "Austin & Petzold Kd(l) scaled from Kd(490)", z, wl,
                   np.broadcast_to(aph, (z.size, wl.size)),
                   np.broadcast_to(Kd, (z.size, wl.size)),
                   Ed, np.trapezoid(Ed, wl, axis=1), zeu)


def wrm_(chl, aph_443, kd490, dz=0.5, zmax=250.0, **_):
    """WRMe: Austin & Petzold Kd(l) scaled from Kd(490).

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3] (unused).
    aph_443 : float
        Phytoplankton absorption at 443 nm [m-1].
    kd490 : float
        Kd(490) [m-1].
    dz : float, optional
        Depth step [m]. Default 0.5.
    zmax : float, optional
        Deepest depth [m]. Default 250.
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    wl = wrm_WAVELENGTHS
    z = np.arange(0, zmax + dz / 2, dz)
    aph440 = float(aph440_from_aph443(aph_443))
    aph = aph440 * aph_relative(aph440, wl)
    Kd = kd_from_kd490(kd490, wl)
    Ed = _norm(par_spectrum(wl) * np.exp(-np.outer(z, Kd)), wl)
    return _finish("WRMe", "Austin & Petzold Kd(l) scaled from Kd(490)", z, wl,
                   np.broadcast_to(aph, (z.size, wl.size)),
                   np.broadcast_to(Kd, (z.size, wl.size)),
                   Ed, np.trapezoid(Ed, wl, axis=1), float(wrm_euphotic_depth(kd490)))


def cafe_(chl, lat, yd, sst, mld, PAR, aph_443, adg_443, bbp_443, bbp_s, **_):
    """CAFE: Lee (2005) Kd at the noon zenith, aph raised below the MLD (Step 9).

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    sst : float
        Temperature [degrees C].
    mld : float
        Mixed-layer depth [m].
    PAR : float
        Daily PAR [mol photons m-2 d-1].
    aph_443, adg_443, bbp_443, bbp_s : float
        GIOP-style IOPs.
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    o = cafe(PAR, chl, mld, lat, yd, aph_443, adg_443, bbp_443, bbp_s, sst,
             full_output=True)
    wl, z = o["wavelengths"], o["zseq"]
    fact = o["aphi_fact"]
    aph = o["aphi"][None, :] * fact[:, None]
    kd = kd_lee2005(o["aw"] + aph + o["adg"], o["bb"], o["solzen"])
    dz = z[1] - z[0]
    att = np.ones((z.size, wl.size))
    att[1:] = np.cumprod(np.exp(-kd[1:] * dz), axis=0)
    Ed = PAR_SPECTRUM[None, :] * att
    Ed = Ed / trapz_w(Ed[0])
    par = trapz_w(Ed)
    return _finish("CAFE",
                   "GIOP IOPs, Lee 2005 Kd at noon zenith, a_ph raised below the MLD",
                   z, wl, aph, kd, Ed, par, o["zeu"])


def abpm_(lat, yd, sst, aph_443, adg_443, bbp_443, bbp_s, dz=0.25, zmax=250.0, **_):
    """AbPM and Zoffoli (same optics): Lee (2005) Kd at the mean daylight zenith.

    Parameters
    ----------
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    sst : float
        Temperature [degrees C].
    aph_443, adg_443, bbp_443, bbp_s : float
        GIOP-style IOPs.
    dz : float, optional
        Depth step [m]. Default 0.25.
    zmax : float, optional
        Deepest depth [m]. Default 250.
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    wl = abpm_WAVELENGTHS
    z = np.arange(0, zmax + dz / 2, dz)
    aw = water.calc_aw(wl)
    aph = aph_spectrum_lee1998(aph_443, wl)
    adg = adg_443 * np.exp(-0.015 * (wl - 443))
    bbw = betasw_ZHH2009(wl, 35.0, sst) / 2
    bb = bbw + bbp_443 * (443 / wl) ** bbp_s
    zen = mean_daylight_zenith_deg(lat, yd)
    Kd = abpm_kd(aw + aph + adg, bb, bbw, zen, "lee2005")
    Ed = _norm(par_spectrum(wl) * np.exp(-np.outer(z, Kd)), wl)
    return _finish("AbPM / Zoffoli",
                   "GIOP IOPs, Lee 2005 Kd at the mean daylight zenith", z, wl,
                   np.broadcast_to(aph, (z.size, wl.size)),
                   np.broadcast_to(Kd, (z.size, wl.size)),
                   Ed, np.trapezoid(Ed, wl, axis=1))


def cbpm2(chl, lat, yd, mld, kd490, bbp_443, PAR, **_):
    """CbPM2: nine bands, Austin & Petzold Kd in the mixed layer, Chl-dependent below.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    mld : float
        Mixed-layer depth [m].
    kd490 : float
        Kd(490) [m-1].
    bbp_443 : float
        Particulate backscatter at 443 nm [m-1].
    PAR : float
        Daily PAR [mol photons m-2 d-1].
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    DL = daylength_hours(lat, yd)
    o = cbpm2_model(chl, bbp_443, PAR, kd490, mld, 0.0, DL, full_output=True)
    wl, z = LAMBDA, o["z"]
    Kl = austin_petzold_1986(wl, kd490)
    Kdif = Kl - (KW + X * chl ** E)
    Ez = np.empty((z.size, wl.size))
    kd = np.empty((z.size, wl.size))
    chlz = o["chl"]
    E0 = PAR_FRACTION * SURFACE_TRANSMISSION
    for m in range(z.size):
        if z[m] <= mld:
            kd[m] = Kl
            Ez[m] = E0 * np.exp(-Kl * z[m])
        else:
            prev_chl = chlz[m - 1] if m else chl
            prev_E = Ez[m - 1] if m else E0
            kd[m] = KW + X * prev_chl ** E + Kdif
            Ez[m] = prev_E * np.exp(-kd[m])
    Ez = np.vstack([E0[None, :], Ez])
    kd = np.vstack([Kl[None, :], kd])
    z = np.concatenate([[0.0], z])
    Ed = Ez / np.trapezoid(Ez[0], wl)
    return _finish("CbPM2",
                   "9 bands; Austin & Petzold Kd(l) from Kd(490), "
                   "Chl-dependent below the MLD",
                   z, wl, None, kd, Ed, np.trapezoid(Ed, wl, axis=1))


# -------------------------------------------------------------------------------
# broadband
def _broad(label, optics, kpar, zmax=250.0, dz=0.5, zeu=None):
    """Broadband light field from K_PAR.

    Parameters
    ----------
    label, optics : str
        Model name and description.
    kpar : float or ndarray
        K_PAR [m-1], constant or per depth.
    zmax : float, optional
        Deepest depth [m]. Default 250.
    dz : float, optional
        Depth step [m]. Default 0.5.
    zeu : float, optional
        The model's own euphotic depth [m].

    Returns
    -------
    dict
        Light field with ``wl``, ``aph`` and ``Ed`` set to None.
    """
    z = np.arange(0, zmax + dz / 2, dz)
    k = np.broadcast_to(np.asarray(kpar, float),
                        z.shape) if np.ndim(kpar) == 0 else np.asarray(kpar, float)
    par = np.exp(-np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * dz)]))
    return _finish(label, optics, z, None, None, k, None, par, zeu)


def kpar_morel(kd490, **_):
    """K_PAR from Kd(490) (Morel et al. 2007): Kiefer & Mitchell, Hirawake, DRPP.

    Parameters
    ----------
    kd490 : float
        Kd(490) [m-1].
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    k = float(kdpar_morel2007(kd490))
    return _broad("K_PAR (Morel 2007)",
                  "K_PAR from Kd(490); Kiefer–Mitchell, Hirawake, DRPP", k,
                  zeu=np.log(100) / k)


def marra(chl, sst, **_):
    """Marra et al. (2003): K_PAR = Kw + a*(T) Chl(z) + Kx per 2 m layer.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    sst : float
        Temperature [degrees C].
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    z = np.arange(50) * 2.0
    cz = marra03_chl_profile(chl, z)
    k = K_W + float(astar_total(sst)) * cz + K_X
    zf = np.arange(0, 98.0 + 0.25, 0.5)
    return _broad("Marra 2003", "K_PAR = Kw + a*(T) Chl(z) + Kx per 2 m layer",
                  np.interp(zf, z, k), zmax=98.0)


def vgpm_family(chl, **_):
    """VGPM family: only Zeu (Morel & Berthon 1989), with K = 4.6 / Zeu implied.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    zeu = float(zeu_morel_berthon1989(chl))
    return _broad("VGPM family (implied)",
                  "only Zeu (Morel & Berthon 1989); K = 4.6/Zeu implied",
                  4.6 / zeu, zeu=zeu)


def dierssen(chl, **_):
    """Dierssen et al. (2000): only Zeu = 48.8 Chl^-0.36, with K = 4.6 / Zeu implied.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    zeu = float(zeu_dierssen2000(chl))
    return _broad("Dierssen 2000 (implied)",
                  "only Zeu = 48.8 Chl^-0.36 (Dierssen 2000); K = 4.6/Zeu implied",
                  4.6 / zeu, zeu=zeu)


def nelson_smith(chl, **_):
    """Howard & Yoder: K_PAR = 0.04 + 0.0088 Chl + 0.054 Chl^0.66 (Nelson & Smith 1991).

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    return _broad("Howard & Yoder (Nelson & Smith K_PAR)",
                  "K_PAR = 0.04 + 0.0088 Chl + 0.054 Chl^0.66 (Nelson & Smith 1991)",
                  float(kpar_nelson_smith(chl)))


def balch(chl, **_):
    """Balch et al. (1992): K = 10^(0.39 log10 Csat - 0.80), with Chl as Csat.

    Parameters
    ----------
    chl : float
        Surface Chl, used as satellite pigment [mg m-3].
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    return _broad("Balch 1992", "K = 10^(0.39 log10 Csat - 0.80) (Balch et al. 1992)",
                  float(k_balch(chl)))


def brewin17_(chl, mld, version="brewin17", dz=0.5, zmax=250.0, **_):
    """Brewin et al. (2017): K_PAR from Zeu, weighted by the Chl profile.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    mld : float
        Mixed-layer depth [m] (ignored for the Curran 2018 version).
    version : {'brewin17', 'curran18'}, optional
        Parameter set.
    dz : float, optional
        Depth step [m]. Default 0.5.
    zmax : float, optional
        Deepest depth [m]. Default 250.
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring). Below 1.5 Zp, where the model
        stops, K is the clear-water value K_c.
    """
    zp = float(brewin17_zeu(chl))
    z = np.arange(0, zmax + dz / 2, dz)
    b = brewin17_chl_profile(chl, z, zp, None if version == "curran18" else mld,
                              version)
    k = brewin17_kpar(b, z, zp)
    k = np.where(z <= 1.5 * zp, k, 4.6 / brewin17_zeu(CHL_KC))
    label = "Curran 2018" if version == "curran18" else "Brewin 2017"
    return _broad(label, "K_PAR = 4.6/Zp(Chl), scaled by the Chl profile", k,
                  zmax, dz, zeu=zp)


def curran18_(chl, dz=0.5, zmax=250.0, **_):
    """Curran et al. (2018): as Brewin et al. (2017), always the stratified profile.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    dz : float, optional
        Depth step [m]. Default 0.5.
    zmax : float, optional
        Deepest depth [m]. Default 250.
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    return brewin17_(chl, None, "curran18", dz, zmax)


def fox_(chl, **_):
    """Fox et al. (2020, 2022): K_PAR from Chl (Morel et al. 2007), Zeu = 4.6 / K.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    k = float(kd_par(chl))
    return _broad("Fox 2022", "K_PAR = 0.0166 + 0.0773 Chl^0.6715 (Morel et al. 2007)",
                  k, zeu=4.6 / k)


def asanuma_(chl, **_):
    """Asanuma et al. (2000): PAR% = 10^[(-0.025 Chl - 0.017) z + 2].

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    k = (0.025 * chl + 0.017) * np.log(10.0)
    return _broad("Asanuma 2000", "K_PAR = ln(10) (0.025 Chl + 0.017), empirical", k,
                  zeu=2.0 / (0.025 * chl + 0.017))


def hoepffner94_(chl, lat, yd, province=5, dz=0.5, zmax=250.0, **_):
    """Hoepffner et al. (1994): Prieur & Sathyendranath optics at noon.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    province : int, optional
        Province 1-5. Default 5 (uniform Chl).
    dz : float, optional
        Depth step [m]. Default 0.5.
    zmax : float, optional
        Deepest depth [m]. Default 250.
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring). The mean cosine is that of direct
        noon light after refraction.
    """
    wl = np.asarray(config.wavelengths, float)
    z = np.arange(0, zmax + dz / 2, dz)
    B = hoepffner94_chl_profile(chl, z, province)
    aph, at, bbt = hoepffner94_iops(B, wl)
    mu = float(refracted_mu(solar_cosine(lat, yd, 0.5)))
    K = (at + bbt) / mu
    tau = np.vstack([np.zeros(wl.size), np.cumsum(K[:-1] * dz, axis=0)])
    Ed = _norm(par_spectrum(wl) * np.exp(-tau), wl)
    return _finish("Hoepffner 1994", "Prieur & Sathyendranath IOPs, (a + bb) / mu",
                   z, wl, aph, K, Ed, np.trapezoid(Ed, wl, axis=1))


def k490_zeu(kd490, **_):
    """Hill et al. (2013): Kd(490) as K_PAR, with Zeu = 4.6 / Kd(490).

    Parameters
    ----------
    kd490 : float
        Kd(490) [m-1].
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    return _broad("Hill 2013 (ArcPP)", "only Zeu = 4.6 / Kd(490); K = Kd(490) implied",
                  kd490, zeu=4.6 / kd490)


def k490_only(kd490, **_):
    """CbPM 2005 and Arteaga: Kd(490) used as K_PAR for the mixed-layer light.

    Parameters
    ----------
    kd490 : float
        Kd(490) [m-1].
    **_
        Other scenario keywords, ignored.

    Returns
    -------
    dict
        Light field (see the module docstring).
    """
    return _broad("K490 (CbPM 2005, Arteaga)",
                  "Kd(490) used as K_PAR for mixed-layer light", kd490)




SPECTRAL = (psm, morel91, uitz10, ondrusek01, belanger13, arrigo08, wrm_, cafe_, abpm_,
            cbpm2)
BROADBAND = (kpar_morel, marra, vgpm_family, k490_only)


def all_fields(**scenario):
    """Light fields of every model for one scenario.

    Parameters
    ----------
    **scenario
        Keyword arguments as taken by the individual functions: ``chl``, ``lat``,
        ``yd``, ``sst``, ``mld``, ``PAR``, ``kd490``, ``aph_443``, ``adg_443``,
        ``bbp_443`` and ``bbp_s``.

    Returns
    -------
    list of dict
        Spectral models first, then broadband ones.
    """
    return [f(**scenario) for f in SPECTRAL + BROADBAND]
