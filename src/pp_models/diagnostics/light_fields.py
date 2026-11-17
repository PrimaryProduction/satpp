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

The surface light is normalised to PAR(0-) = 1 so that the fields of different models can be
compared. "Noon" is the middle of the photoperiod; AbPM and Zoffoli use the mean daylight
zenith angle, as the models do. Each function reproduces the attenuation code of its model
module, so any change there should be made here too.

Inputs follow the catalogue notebooks: surface Chl [mg m-3], SST, MLD, latitude, yearday,
GIOP-style IOPs (aph_443, adg_443, bbp_443, bbp_s) and Kd(490).
"""
import datetime as dt

import numpy as np

from .. import config
from ..astronomy import daylight
from ..astronomy.solar import daylength_hours, mean_daylight_zenith_deg, solar_cosine
from ..chlorophyll import profiles
from ..chlorophyll import uitz2006
from ..light import surface
from ..light import underwater
from ..light.spectra import PAR_SPECTRUM, par_spectrum
from ..light.underwater import propagate, refracted_mu
from ..models import abpm, cafe, cbpm, marra03, wrm
from ..models import arrigo08 as _arrigo
from ..optics import case1, water
from ..optics.attenuation import austin_petzold_1986, kd_lee2005, kdpar_morel2007
from ..optics.case1 import WAVELENGTHS
from ..optics.euphotic import zeu_morel_berthon1989, zeu_morel_maritorena2001
from ..optics.phytoplankton import aph440_from_aph443, aph_spectrum_lee1998, bricaud_astar, calc_ac
from ..optics.water import betasw_ZHH2009


def _finish(label, optics, z, wl, aph, kd, Ed, par, zeu=None):
    par = np.asarray(par, float)
    if zeu is None:
        below = np.nonzero(par < 0.01)[0]
        zeu = float(z[below[0]]) if below.size else float(z[-1])
    return dict(label=label, optics=optics, z=np.asarray(z, float), wl=wl, aph=aph, kd=kd,
                Ed=Ed, par=par, zeu=float(zeu))


def _noon_mu(lat, yd):
    cosz = float(solar_cosine(lat, yd, 0.5))
    return cosz, float(refracted_mu(cosz))


def _norm(Ed, wl):
    return Ed / np.trapezoid(Ed[0], wl)


# ------------------------------------------------------------------------------- spectral
def psm(chl, lat, yd, **_):
    """PSM: layer-by-layer absorption from the Chl profile, direct + diffuse surface light."""
    z, wl = config.depths, config.wavelengths
    cz = profiles.sinusodal_profile(chl)
    dtm = dt.datetime(2020, 1, 1, 12) + dt.timedelta(days=int(yd) - 1)
    irs = surface.instant(dtm, lat, 1.0, wavelengths=wl)
    zen = np.rad2deg(daylight.zenith(dtm, lat))
    irz = underwater.compute_profile(cz, zen, irs["direct"], irs["diffuse"], wavelengths=wl)
    Ed = _norm(irz["Iz"], wl)
    aph, _ = calc_ac(cz, wavelengths=wl)
    with np.errstate(divide="ignore", invalid="ignore"):
        kd = -np.gradient(np.log(np.maximum(irz["Iz"], 1e-300)), z, axis=0)
    return _finish("PSM", "absorption + scattering per layer from the Chl profile (Gaussian DCM)",
                   z, wl, aph, kd, Ed, np.trapezoid(Ed, wl, axis=1), irz["euphotic_depth"])


def _case1(label, optics, cz, lat, yd, sst, dz):
    wl = WAVELENGTHS
    z = np.arange(cz.size) * dz
    _, mu = _noon_mu(lat, yd)
    kd = case1.kd(np.maximum(cz, 1e-4), mu, wl, sst)
    Ed = _norm(propagate(par_spectrum(wl), kd, dz), wl)
    aph = cz[:, None] * bricaud_astar(np.maximum(cz, 1e-4), wl)
    return _finish(label, optics, z, wl, aph, kd, Ed, np.trapezoid(Ed, wl, axis=1))


def morel91(chl, lat, yd, sst, dz=0.5, zmax=250.0, **_):
    cz = np.full(int(zmax / dz) + 1, float(chl))
    return _case1("Morel 1991", "Case-1 Lee 2005 Kd from Chl, uniform Chl", cz, lat, yd, sst, dz)


def ondrusek01(chl, lat, yd, sst, dz=0.5, zmax=250.0, **_):
    cz = np.full(int(zmax / dz) + 1, float(chl))
    return _case1("Ondrusek 2001", "Case-1 Lee 2005 Kd from Chl, uniform Chl", cz, lat, yd, sst, dz)


def uitz10(chl, lat, yd, sst, mld, dz=0.5, **_):
    zeu0 = zeu_morel_maritorena2001(uitz2006.chl_zeu_stratified(chl))
    z = np.arange(0, 1.5 * max(zeu0, 1.0) + dz / 2, dz)
    prof, regime, zeu = uitz2006.class_profiles(chl, mld, z)
    z = np.arange(0, max(1.5 * zeu, 100.0) + dz / 2, dz)
    prof, regime, zeu = uitz2006.class_profiles(chl, mld, z)
    ctot = sum(prof.values())
    o = _case1("Uitz 2010", f"Case-1 Lee 2005 Kd from the Uitz {regime} Chl profile", ctot, lat, yd, sst, dz)
    o["zeu"] = float(zeu)
    return o


def belanger13(chl, lat, yd, sst, dz=0.5, zmax=250.0, **_):
    wl = WAVELENGTHS
    z = np.arange(0, zmax + dz / 2, dz)
    iop = case1.iops(chl, wl, sst=sst)
    _, mu = _noon_mu(lat, yd)
    zen = np.rad2deg(np.arccos(np.clip(mu, 1e-3, 1)))
    Kd = kd_lee2005(iop["a"], iop["bb"], zen)
    Ed = _norm(par_spectrum(wl) * np.exp(-np.outer(z, Kd)), wl)
    return _finish("Bélanger 2013", "Case-1 IOPs, Lee 2005 Kd constant with depth", z, wl,
                   np.broadcast_to(iop["aph"], (z.size, wl.size)), np.broadcast_to(Kd, (z.size, wl.size)),
                   Ed, np.trapezoid(Ed, wl, axis=1))


def arrigo08(chl, lat, yd, sst, mld, dz=1.0, zmax=250.0, **_):
    wl = WAVELENGTHS
    z = np.arange(0, zmax + dz / 2, dz)
    cz = _arrigo.chl_profile(chl, z, mld)
    _, mu = _noon_mu(lat, yd)
    kd = _arrigo.kd_spectrum(cz, mu, wl, sst)
    Ed = _norm(propagate(par_spectrum(wl), kd, dz), wl)
    aph = cz[:, None] * bricaud_astar(cz, wl)
    return _finish("Arrigo 2008", "Kd = (a + bb)/mu with Arrigo's detritus and CDOM terms, Chl decaying below the MLD",
                   z, wl, aph, kd, Ed, np.trapezoid(Ed, wl, axis=1))


def wrm_(chl, aph_443, kd490, dz=0.5, zmax=250.0, **_):
    wl = wrm.WAVELENGTHS
    z = np.arange(0, zmax + dz / 2, dz)
    aph440 = float(aph440_from_aph443(aph_443))
    aph = aph440 * wrm.aph_relative(aph440, wl)
    Kd = wrm.kd_from_kd490(kd490, wl)
    Ed = _norm(par_spectrum(wl) * np.exp(-np.outer(z, Kd)), wl)
    return _finish("WRMe", "Austin & Petzold Kd(l) scaled from Kd(490)", z, wl,
                   np.broadcast_to(aph, (z.size, wl.size)), np.broadcast_to(Kd, (z.size, wl.size)),
                   Ed, np.trapezoid(Ed, wl, axis=1), float(wrm.euphotic_depth(kd490)))


def cafe_(chl, lat, yd, sst, mld, PAR, aph_443, adg_443, bbp_443, bbp_s, **_):
    """CAFE: Lee 2005 Kd at the noon zenith; below the MLD a_ph is raised (Step 9) and Kd recomputed."""
    o = cafe.cafe(PAR, chl, mld, lat, yd, aph_443, adg_443, bbp_443, bbp_s, sst, full_output=True)
    wl, z = o["wavelengths"], o["zseq"]
    fact = o["aphi_fact"]
    aph = o["aphi"][None, :] * fact[:, None]
    kd = kd_lee2005(o["aw"] + aph + o["adg"], o["bb"], o["solzen"])
    dz = z[1] - z[0]
    att = np.ones((z.size, wl.size))
    att[1:] = np.cumprod(np.exp(-kd[1:] * dz), axis=0)
    Ed = PAR_SPECTRUM[None, :] * att
    Ed = Ed / cafe.trapz_w(Ed[0])
    par = cafe.trapz_w(Ed)
    return _finish("CAFE", "GIOP IOPs, Lee 2005 Kd at noon zenith, a_ph raised below the MLD",
                   z, wl, aph, kd, Ed, par, o["zeu"])


def abpm_(lat, yd, sst, aph_443, adg_443, bbp_443, bbp_s, dz=0.25, zmax=250.0, **_):
    """AbPM and Zoffoli (same optics): GIOP IOPs, Lee 2005 Kd at the mean daylight zenith."""
    wl = abpm.WAVELENGTHS
    z = np.arange(0, zmax + dz / 2, dz)
    aw = water.calc_aw(wl)
    aph = aph_spectrum_lee1998(aph_443, wl)
    adg = adg_443 * np.exp(-0.015 * (wl - 443))
    bbw = betasw_ZHH2009(wl, 35.0, sst) / 2
    bb = bbw + bbp_443 * (443 / wl) ** bbp_s
    zen = mean_daylight_zenith_deg(lat, yd)
    Kd = abpm.kd(aw + aph + adg, bb, bbw, zen, "lee2005")
    Ed = _norm(par_spectrum(wl) * np.exp(-np.outer(z, Kd)), wl)
    return _finish("AbPM / Zoffoli", "GIOP IOPs, Lee 2005 Kd at the mean daylight zenith", z, wl,
                   np.broadcast_to(aph, (z.size, wl.size)), np.broadcast_to(Kd, (z.size, wl.size)),
                   Ed, np.trapezoid(Ed, wl, axis=1))


def cbpm2(chl, lat, yd, mld, kd490, bbp_443, PAR, **_):
    """CbPM2: nine bands, Austin & Petzold Kd(l) in the mixed layer, Chl-dependent below it."""
    DL = daylength_hours(lat, yd)
    o = cbpm.cbpm2(chl, bbp_443, PAR, kd490, mld, 0.0, DL, full_output=True)
    wl, z = cbpm.LAMBDA, o["z"]
    Kl = austin_petzold_1986(wl, kd490)
    Kdif = Kl - (cbpm.KW + cbpm.X * chl ** cbpm.E)
    Ez = np.empty((z.size, wl.size))
    kd = np.empty((z.size, wl.size))
    chlz = o["chl"]
    E0 = cbpm.PAR_FRACTION * cbpm.SURFACE_TRANSMISSION
    for m in range(z.size):
        if z[m] <= mld:
            kd[m] = Kl
            Ez[m] = E0 * np.exp(-Kl * z[m])
        else:
            prev_chl = chlz[m - 1] if m else chl
            prev_E = Ez[m - 1] if m else E0
            kd[m] = cbpm.KW + cbpm.X * prev_chl ** cbpm.E + Kdif
            Ez[m] = prev_E * np.exp(-kd[m])
    Ez = np.vstack([E0[None, :], Ez])
    kd = np.vstack([Kl[None, :], kd])
    z = np.concatenate([[0.0], z])
    Ed = Ez / np.trapezoid(Ez[0], wl)
    return _finish("CbPM2", "9 bands; Austin & Petzold Kd(l) from Kd(490), Chl-dependent below the MLD",
                   z, wl, None, kd, Ed, np.trapezoid(Ed, wl, axis=1))


# ------------------------------------------------------------------------------- broadband
def _broad(label, optics, kpar, zmax=250.0, dz=0.5, zeu=None):
    z = np.arange(0, zmax + dz / 2, dz)
    k = np.broadcast_to(np.asarray(kpar, float), z.shape) if np.ndim(kpar) == 0 else np.asarray(kpar, float)
    par = np.exp(-np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * dz)]))
    return _finish(label, optics, z, None, None, k, None, par, zeu)


def kpar_morel(kd490, **_):
    """K_PAR from Kd(490) (Morel et al. 2007): Kiefer-Mitchell, Hirawake and DRPP."""
    k = float(kdpar_morel2007(kd490))
    return _broad("K_PAR (Morel 2007)", "K_PAR from Kd(490); Kiefer–Mitchell, Hirawake, DRPP", k,
                  zeu=np.log(100) / k)


def marra(chl, sst, **_):
    z = np.arange(50) * 2.0
    cz = marra03.chl_profile(chl, z)
    k = marra03.K_W + float(marra03.astar_total(sst)) * cz + marra03.K_X
    zf = np.arange(0, 98.0 + 0.25, 0.5)
    return _broad("Marra 2003", "K_PAR = Kw + a*(T) Chl(z) + Kx per 2 m layer", np.interp(zf, z, k), zmax=98.0)


def vgpm_family(chl, **_):
    zeu = float(zeu_morel_berthon1989(chl))
    return _broad("VGPM family (implied)", "only Zeu (Morel & Berthon 1989); K = 4.6/Zeu implied",
                  4.6 / zeu, zeu=zeu)


def k490_only(kd490, **_):
    return _broad("K490 (CbPM 2005, Arteaga)", "Kd(490) used as K_PAR for mixed-layer light", kd490)




SPECTRAL = (psm, morel91, uitz10, ondrusek01, belanger13, arrigo08, wrm_, cafe_, abpm_, cbpm2)
BROADBAND = (kpar_morel, marra, vgpm_family, k490_only)


def all_fields(**scenario):
    """Light fields of every model for one scenario (keyword arguments as in the functions)."""
    return [f(**scenario) for f in SPECTRAL + BROADBAND]
