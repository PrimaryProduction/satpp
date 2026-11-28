"""
Hybrid PSM / CAFE / AbPM / WRM primary production framework.

Production at depth z and time t is written in one form for PSM and CAFE:

    S(z,t)    light-limited rate   (what production would be if nothing saturated)
    Pmax(z)   light-saturated rate
    P(z,t)  = Pmax * f(S / Pmax)

with three interchangeable P-I shapes f:
    'exp'    : 1 - exp(-x)            (Platt et al. 1980, PSM)
    'jassby' : tanh(x)                (Jassby & Platt 1976)
    'cafe'   : x * tanh(1/x)          (implied by CAFE's phi = phi_max * tanh(Ek/E))

and interchangeable components (AbPM's physiology works on daily doses and returns P
directly):

    optics      'psm'  : shifted-Gaussian Chl(z) x Brewin size-class a*(l), CDOM tied
                         to aphi(440), Chl-based particle backscatter
                         (satpp.light.underwater)
                'cafe' : satellite IOPs (GIOP aph443 with Bricaud shape, adg443,
                bbp443),
                         uniform in the mixed layer, aphi raised below the MLD (Eq. 18)
                'abpm' : QAA-style IOPs: aph(443) with the Lee et al. (1998) shape,
                constant
                         with depth, adg slope 0.015, bbp443
    light       'psm'  : Bird clear-sky direct + diffuse spectra scaled to daily PAR,
                         Fresnel reflection, real solar zenith at every time step,
                         K = (a + bb)/mu_d, scalar irradiance = Ed/mu_d
                'cafe' : sinusoidal day, ASTM spectrum, 0.95 surface loss, Lee et al.
                (2005)
                         Kd at noon zenith, scalar factor Eu from Q_PAR (Eq. 11)
                'abpm' : sinusoidal day, ASTM spectrum, no surface loss, Lee et al.
                (2005) Kd
                         at the mean daylight zenith, downwelling irradiance (no scalar
                         factor)
                'wrm'  : sinusoidal day, ASTM spectrum, no surface loss, Kd(l) from
                Kd(490) with
                         Austin & Petzold (1986), constant with depth, scalar irradiance
                         = Ed/0.8
    physiology  'psm'  : alpha^B, P^B_m per unit Chl; spectral alpha^B(l) = alpha^B
    a*(l)/abar*
                'cafe' : phi_max(Ek), Ek from the Behrenfeld et al. (2016)
                photoacclimation
                         model, saturation tested against PUR = int(aphi E0)/abar_phi
                'wrm'  : WRMe (Mili, Lohrenz et al. 2026): P^aph_max and phi_max from
                Kd(490)
                         (northern Gulf of Mexico fits), Pmax = aph(440) P^aph_max,
                         exponential shape
                'abpm' : phi(z) = phi_m K_phi/(K_phi + PARday(z)) exp(-nu PARday(z))
                applied to the
                         absorbed light (Kiefer & Mitchell 1983; Wu et al. 2024). Light
                         saturation is a function of the DAILY light dose, so there is
                         no P-I shape in time.

Everything is computed as true instantaneous rates: irradiance in umol photons m-2 s-1,
production in mg C m-3 h-1, integrated over the actual day length. CAFE's day-length
quirk can be reproduced with osu_daylength=True and its constant with
spectral_factor=1.3.

Exact links between the two parameterisations (43.2 = 12 mg C/mmol * 3600 s/h / 1000):
    phi   = alpha^B / (43.2 * abar*)          Ek    = P^B_m / alpha^B
    alpha^B = 43.2 * phi * abar*              P^B_m = alpha^B * Ek
"""

import numpy as np
import pandas as pd

from . import config
from .astronomy import daylight
from .astronomy.solar import mean_daylight_zenith_deg, noon_zenith_deg
from .chlorophyll import profiles
from .light import surface
from .light.spectra import PAR_SPECTRUM, WAVELENGTHS_10NM, par_spectrum
from .models import cbpm2
from .models.abpm import K_PHI, NU, PHI_M, quantum_yield
from .models.cafe import aphi_factor, ek_profile, phimax_from_ek
from .models.cafe import iops as cafe_iops
from .models.wrm import MU, euphotic_depth, kd_from_kd490, phi_max_est, pmax_aph440_est
from .optics import water
from .optics.attenuation import kd490_morel_maritorena2001, kd_lee2005, kdpar_morel2007
from .optics.case1 import giop_inputs
from .optics.phytoplankton import aph_spectrum_lee1998, calc_ac
from .optics.water import betasw_ZHH2009

MGC_H_PER_UMOLC_S = 43.2          # umol C m-3 s-1  ->  mg C m-3 h-1
EINST_H_TO_UMOL_S = 1e6 / 3600.0  # Einst m-2 h-1   ->  umol m-2 s-1
# legacy PSM: alpha^B per (W m-2) -> per (Einst m-2 h-1) uses 1/this
W_TO_EINST_H = 2.77 * 36.0 / 6022.0


# --------------------------------------------------------------------------------------
# Scenario and helpers
# --------------------------------------------------------------------------------------
def scenario(date, lat, PAR, chl, mld, sst=15.0, sigma=24.0, rho=0.1, z_m=60.0,
             yellow_substance=0.3, alpha_b=0.03, pbm=4.0, iops=None, zno3=None,
             name=""):
    """Bundle the inputs that all components need.

    Parameters
    ----------
    date : datetime-like
        Date.
    lat : float
        Latitude [degrees north].
    PAR : float
        Daily PAR [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    mld : float
        Mixed-layer depth [m].
    sst : float, optional
        Temperature [degrees C]. Default 15.
    sigma, rho, z_m : float, optional
        Parameters of the PSM Chl profile (see
        `satpp.chlorophyll.profiles.sinusodal_profile`). Defaults 24, 0.1, 60.
    yellow_substance : float, optional
        CDOM at 440 nm as a fraction of aph(440). Default 0.3.
    alpha_b : float, optional
        PSM alpha^B [mg C (mg Chl)-1 h-1 (umol m-2 s-1)-1]. Default 0.03.
    pbm : float, optional
        PSM P^B_m [mg C (mg Chl)-1 h-1]. Default 4.
    iops : dict, optional
        GIOP-style inputs; derived from `chl` with `case1_iops` when not given.
    zno3 : float, optional
        Nitracline depth [m].
    name : str, optional
        Label.

    Returns
    -------
    dict
        The inputs, with the date as a Timestamp and the GIOP-style IOPs.
    """
    s = dict(name=name, date=pd.to_datetime(date), lat=lat, PAR=PAR, chl=chl, mld=mld,
             sst=sst, sigma=sigma, rho=rho, z_m=z_m, yellow_substance=yellow_substance,
             alpha_b=alpha_b, pbm=pbm, zno3=zno3)
    s.update(case1_iops(chl, yellow_substance) if iops is None else iops)
    return s


def case1_iops(chl, yellow_substance=0.3):
    """GIOP-style inputs from Chl.

    Wrapper of `satpp.optics.case1.giop_inputs`.

    Parameters
    ----------
    chl : float
        Chl [mg m-3].
    yellow_substance : float, optional
        adg(440) as a fraction of aph(440). Default 0.3.

    Returns
    -------
    dict
        ``aph_443``, ``adg_443``, ``bbp_443`` and ``bbp_s``.
    """
    return giop_inputs(chl, yellow_substance)


def daylength_days(s):
    """Day length of a scenario.

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.

    Returns
    -------
    float
        Day length [d].
    """
    return daylight.daylength_hours(s["date"], s["lat"]) / 24.0


def time_grid(s, nt):
    """Time steps for a scenario.

    Mid-points of `nt` equal intervals between sunrise and sunset.

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.
    nt : int
        Number of time steps between sunrise and sunset.

    Returns
    -------
    times : DatetimeIndex
        Interval mid-points.
    frac : ndarray
        Fraction of the photoperiod at each mid-point.
    dt_h : float
        Interval length [h].
    """
    times, dt_h = daylight.time_midpoints(s["date"], s["lat"], nt)
    return times, (np.arange(nt) + 0.5) / nt, dt_h


def wl_weights(wl, rule="trapz"):
    """Weights for integrating over wavelength.

    Parameters
    ----------
    wl : ndarray
        Wavelengths [nm].
    rule : {'trapz', 'psm'}, optional
        Trapezoid rule (default), or band widths including the last band as in
        ``light_field.ipynb``.

    Returns
    -------
    ndarray
        Weights [nm].
    """
    if rule == "psm":   # light_field.ipynb convention: d_lambda including the last band
        return np.append(np.diff(wl), np.diff(wl)[-1]).astype(float)
    w = np.zeros(wl.size)
    d = np.diff(wl)
    w[:-1] += d / 2
    w[1:] += d / 2
    return w


def psm_to_cafe(alpha_b, pbm, abar_star):
    """Convert PSM P-I parameters to a quantum yield and Ek.

    ``phi = alpha^B / (43.2 abar*)``, ``Ek = P^B_m / alpha^B``.

    Parameters
    ----------
    alpha_b : float
        alpha^B [mg C (mg Chl)-1 h-1 (umol m-2 s-1)-1].
    pbm : float
        P^B_m [mg C (mg Chl)-1 h-1].
    abar_star : float
        Mean Chl-specific absorption [m2 (mg Chl)-1].

    Returns
    -------
    dict
        ``phi`` [mol C (mol photons)-1] and ``Ek`` [umol photons m-2 s-1].
    """
    return dict(phi=alpha_b / (MGC_H_PER_UMOLC_S * abar_star), Ek=pbm / alpha_b)


def cafe_to_psm(phi, Ek, abar_star):
    """Convert a quantum yield and Ek to PSM P-I parameters.

    ``alpha^B = 43.2 phi abar*``, ``P^B_m = alpha^B Ek``.

    Parameters
    ----------
    phi : float
        Quantum yield [mol C (mol photons)-1].
    Ek : float
        Saturation irradiance [umol photons m-2 s-1].
    abar_star : float
        Mean Chl-specific absorption [m2 (mg Chl)-1].

    Returns
    -------
    dict
        ``alpha_b`` and ``pbm``.
    """
    alpha_b = MGC_H_PER_UMOLC_S * phi * abar_star
    return dict(alpha_b=alpha_b, pbm=alpha_b * Ek)


# --------------------------------------------------------------------------------------
# Optics modules: return aphi(z,l), a(z,l), bb(z,l), chl(z)
# --------------------------------------------------------------------------------------
def optics_psm(s, wl, depths):
    """PSM optics: Gaussian Chl profile, size-class absorption and Chl backscatter.

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.
    wl : ndarray
        Wavelengths [nm].
    depths : ndarray
        Depths [m].

    Returns
    -------
    dict
        ``aphi``, ``a`` and ``bb`` [m-1], shape (nz, nl), and ``chl`` [mg m-3].
    """
    chlz = profiles.sinusodal_profile(s["chl"], sigma=s["sigma"], rho=s["rho"],
                                      z_m=s["z_m"],
                                         depths=depths)
    aphi, _ = calc_ac(chlz, wavelengths=wl)
    aw, ay, bbr, bw = (water.calc_aw(wl), water.calc_ay(wl), water.calc_bbr(wl),
                       water.calc_bw(wl))
    ay440 = s["yellow_substance"] * aphi[:, np.argmin(np.abs(wl - 440))]
    a = aw + aphi + ay440[:, None] * ay + 2.0 * bbr
    power = -np.log10(chlz)
    bbtilda = np.clip((0.78 + 0.42 * power) * 0.01, 0.0005, 0.01)
    bc = np.maximum(0.407 * chlz[:, None] ** 0.795 * (660.0 / wl) ** power[:, None], 0)
    bb = bc * bbtilda[:, None] + bw * 0.5
    return dict(aphi=aphi, a=a, bb=bb, chl=chlz)


def optics_cafe(s, wl, depths, ek_umol=None, zeu=None):
    """CAFE optics: satellite IOPs, uniform in the mixed layer, aph raised below it.

    Below the MLD aph follows Eq. 18 with the CAFE Ek(z).

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.
    wl : ndarray
        Wavelengths [nm].
    depths : ndarray
        Depths [m].
    ek_umol : ndarray, optional
        Ek(z) [umol photons m-2 s-1]. Default: from `cafe_photoacclimation`.
    zeu : float, optional
        Euphotic depth [m]. Default: from `cafe_photoacclimation`.

    Returns
    -------
    dict
        ``aphi``, ``a`` and ``bb`` [m-1], ``chl`` and the factor ``aphi_fact``.
    """
    o = cafe_iops(s["aph_443"], s["adg_443"], s["bbp_443"], s["bbp_s"], s["chl"],
                  s["sst"], wl)
    if ek_umol is None:
        ek_umol, zeu, _ = cafe_photoacclimation(s,
                                                dict(a=o["a"][None], bb=o["bb"][None]),
                                                wl, depths)
    fact = aphi_factor(ek_umol, depths, s["mld"], zeu)
    aphi = o["aphi"][None, :] * fact[:, None]
    a = o["aw"] + o["adg"] + aphi
    bb = np.broadcast_to(o["bb"], aphi.shape).copy()
    return dict(aphi=aphi, a=a, bb=bb, chl=s["chl"] * fact, aphi_fact=fact)


def optics_abpm(s, wl, depths):
    """AbPM optics: one aph spectrum (Lee et al. 1998 shape) at all depths.

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.
    wl : ndarray
        Wavelengths [nm].
    depths : ndarray
        Depths [m].

    Returns
    -------
    dict
        ``aphi``, ``a`` and ``bb`` [m-1], shape (nz, nl), and ``chl``.
    """
    aw = water.calc_aw(wl)
    aph = aph_spectrum_lee1998(s["aph_443"], wl)
    adg = s["adg_443"] * np.exp(-0.015 * (wl - 443))
    bbw = betasw_ZHH2009(wl, 35.0, s["sst"]) / 2
    bb = bbw + s["bbp_443"] * (443 / wl) ** s["bbp_s"]
    n = depths.size
    return dict(aphi=np.tile(aph, (n, 1)), a=np.tile(aw + aph + adg, (n, 1)),
                bb=np.tile(bb, (n, 1)), chl=np.full(n, float(s["chl"])))


def cafe_photoacclimation(s, optics, wl, depths):
    """CAFE Ek(z) and euphotic depth from the active optics.

    Kd(490) from Lee et al. (2005) at the noon zenith, K_PAR from Morel et al. (2007).

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.
    optics : dict
        Output of one of the ``optics_*`` functions.
    wl : ndarray
        Wavelengths [nm].
    depths : ndarray
        Depths [m].

    Returns
    -------
    ek : ndarray
        Ek(z) [umol photons m-2 s-1].
    zeu : float
        Euphotic depth (0.1 mol m-2 d-1 isolume) [m].
    kdpar : float
        K_PAR [m-1].
    """
    yd = s["date"].day_of_year
    solzen = noon_zenith_deg(s["lat"], yd)
    kd = kd_lee2005(optics["a"][0], optics["bb"][0], solzen)
    kdpar = kdpar_morel2007(np.interp(490, wl, kd))
    zeu = -np.log(0.1 / (s["PAR"] * 0.95)) / kdpar
    ek = ek_profile(s["PAR"], daylength_days(s), kdpar, s["mld"], zeu, depths)
    return ek, zeu, kdpar


# --------------------------------------------------------------------------------------
# Light modules: return scalar irradiance E0(t,z,l) [umol m-2 s-1 nm-1]
# --------------------------------------------------------------------------------------
def _propagate(I0, K, depths):
    """Irradiance through layers of given optics.

    ``Ed(z) = I0 prod exp(-K dz)`` over the layers above z, as in
    `satpp.light.underwater.compute_profile`, but for any a(z, l) and bb(z, l).

    Parameters
    ----------
    I0 : ndarray
        Subsurface irradiance, broadcastable to (..., nl).
    K : ndarray, shape (nz, nl)
        Attenuation [m-1].
    depths : ndarray
        Depths [m].

    Returns
    -------
    ndarray
        Irradiance at the top of each layer.
    """
    dz = np.diff(depths)
    tau = np.vstack([np.zeros(K.shape[1]), np.cumsum(K[:-1] * dz[:, None], axis=0)])
    return I0 * np.exp(-tau)


def light_psm(s, optics, wl, depths, nt):
    """PSM light: clear-sky spectra scaled to daily PAR at the true zenith of each step.

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.
    optics : dict
        Output of one of the ``optics_*`` functions.
    wl : ndarray
        Wavelengths [nm].
    depths : ndarray
        Depths [m].
    nt : int
        Number of time steps between sunrise and sunset.

    Returns
    -------
    E0 : ndarray, shape (nt, nz, nl)
        Scalar irradiance [umol photons m-2 s-1 nm-1].
    frac : ndarray, shape (nt,)
        Fraction of the photoperiod at each time step.
    dt_h : float
        Time step [h].
    """
    times, frac, dt_h = time_grid(s, nt)
    E0 = np.empty((nt, depths.size, wl.size))
    for k, t in enumerate(times):
        irs = surface.instant(t, s["lat"], s["PAR"], wavelengths=wl)
        zen = np.rad2deg(daylight.zenith(t, s["lat"]))
        zenw = np.arcsin(np.sin(np.deg2rad(zen)) / 1.333)
        I0 = irs["direct"] + irs["diffuse"]
        mu_d = (irs["direct"] * np.cos(zenw) + irs["diffuse"] * 0.831) / I0
        E0[k] = _propagate(I0, (optics["a"] + optics["bb"]) / mu_d, depths) / mu_d
    return E0 * EINST_H_TO_UMOL_S, frac, dt_h


def light_cafe(s, optics, wl, depths, nt):
    """CAFE light: sine-shaped day, ASTM spectrum and Kd at the noon zenith.

    Includes the 0.95 surface loss and the scalar factor Eu from Q_PAR (Eq. 11).

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.
    optics : dict
        Output of one of the ``optics_*`` functions.
    wl : ndarray
        Wavelengths [nm].
    depths : ndarray
        Depths [m].
    nt : int
        Number of time steps between sunrise and sunset.

    Returns
    -------
    E0 : ndarray, shape (nt, nz, nl)
        Scalar irradiance [umol photons m-2 s-1 nm-1].
    frac : ndarray, shape (nt,)
        Fraction of the photoperiod at each time step.
    dt_h : float
        Time step [h].
    """
    _, frac, dt_h = time_grid(s, nt)
    DLh = daylight.daylength_hours(s["date"], s["lat"])
    ps = np.interp(wl, WAVELENGTHS_10NM, PAR_SPECTRUM)        # unnormalised ASTM shape
    ps = ps / np.sum(ps * wl_weights(wl))
    solzen = noon_zenith_deg(s["lat"], s["date"].day_of_year)
    kd = kd_lee2005(optics["a"], optics["bb"], solzen)
    # Eu: absorbed light of a homogeneous column with the surface optics equals Q_PAR
    # (Eq. 11)
    w = wl_weights(wl)
    a0, aphi0, kd0 = optics["a"][0], optics["aphi"][0], kd[0]
    Eu = np.sum(w * ps * aphi0 / a0) / np.sum(w * ps * aphi0 / kd0)
    # per unit surface irradiance
    Ed_shape = _propagate(ps, kd, depths)
    E_surf = (np.pi / 2 * s["PAR"] * 0.95 / DLh * np.sin(np.pi * frac)
              * EINST_H_TO_UMOL_S)
    return E_surf[:, None, None] * Ed_shape[None] * Eu, frac, dt_h


def light_abpm(s, optics, wl, depths, nt):
    """AbPM light: downwelling irradiance spread over a sine-shaped day.

    AbPM itself is daily and its physiology only uses daily totals.

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.
    optics : dict
        Output of one of the ``optics_*`` functions.
    wl : ndarray
        Wavelengths [nm].
    depths : ndarray
        Depths [m].
    nt : int
        Number of time steps between sunrise and sunset.

    Returns
    -------
    E0 : ndarray, shape (nt, nz, nl)
        Scalar irradiance [umol photons m-2 s-1 nm-1].
    frac : ndarray, shape (nt,)
        Fraction of the photoperiod at each time step.
    dt_h : float
        Time step [h].
    """
    _, frac, dt_h = time_grid(s, nt)
    DLh = daylight.daylength_hours(s["date"], s["lat"])
    ps = par_spectrum(wl)
    ps = ps / np.sum(ps * wl_weights(wl))
    zen = mean_daylight_zenith_deg(s["lat"], s["date"].day_of_year)
    kd = kd_lee2005(optics["a"], optics["bb"], zen)
    Ed_shape = _propagate(ps, kd, depths)
    E_surf = np.pi / 2 * s["PAR"] / DLh * np.sin(np.pi * frac) * EINST_H_TO_UMOL_S
    return E_surf[:, None, None] * Ed_shape[None], frac, dt_h


def kd490_surface(s, optics, wl):
    """Kd(490) from the surface IOPs of the active optics.

    Lee et al. (2005) at the mean daylight zenith.

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.
    optics : dict
        Output of one of the ``optics_*`` functions.
    wl : ndarray
        Wavelengths [nm].

    Returns
    -------
    float
        Kd(490) [m-1].
    """
    zen = mean_daylight_zenith_deg(s["lat"], s["date"].day_of_year)
    kd = kd_lee2005(optics["a"][0], optics["bb"][0], zen)
    return float(np.interp(490, wl, kd))


def light_wrm(s, optics, wl, depths, nt):
    """WRM light: Kd(l) from Kd(490), constant with depth, scalar irradiance Ed / 0.8.

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.
    optics : dict
        Output of one of the ``optics_*`` functions.
    wl : ndarray
        Wavelengths [nm].
    depths : ndarray
        Depths [m].
    nt : int
        Number of time steps between sunrise and sunset.

    Returns
    -------
    E0 : ndarray, shape (nt, nz, nl)
        Scalar irradiance [umol photons m-2 s-1 nm-1].
    frac : ndarray, shape (nt,)
        Fraction of the photoperiod at each time step.
    dt_h : float
        Time step [h].
    """
    _, frac, dt_h = time_grid(s, nt)
    DLh = daylight.daylength_hours(s["date"], s["lat"])
    ps = par_spectrum(wl)
    ps = ps / np.sum(ps * wl_weights(wl))
    kd = kd_from_kd490(kd490_surface(s, optics, wl), wl)
    Ed_shape = ps * np.exp(-np.outer(depths, kd))
    E_surf = np.pi / 2 * s["PAR"] / DLh * np.sin(np.pi * frac) * EINST_H_TO_UMOL_S
    return E_surf[:, None, None] * Ed_shape[None] / MU, frac, dt_h


# --------------------------------------------------------------------------------------
# Physiology modules: return S(t,z) and Pmax(z) in mg C m-3 h-1
# --------------------------------------------------------------------------------------
def physiology_psm(s, optics, E0, w, alpha_units="umol"):
    """PSM physiology: spectral alpha^B(l) and P^B_m per unit Chl.

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.
    optics : dict
        Output of one of the ``optics_*`` functions.
    E0 : ndarray, shape (nt, nz, nl)
        Scalar irradiance [umol photons m-2 s-1 nm-1].
    w : ndarray, shape (nl,)
        Wavelength integration weights [nm].
    alpha_units : {'umol', 'W'}, optional
        Units of alpha^B. Default 'umol'.

    Returns
    -------
    S : ndarray, shape (nt, nz)
        Light-limited rate [mg C m-3 h-1].
    Pmax : ndarray, shape (nt, nz)
        Light-saturated rate [mg C m-3 h-1].
    """
    aphi = optics["aphi"]
    abar = np.sum(aphi * w, axis=1) / np.sum(w)
    alpha = s["alpha_b"] * aphi / abar[:, None]                 # alpha^B(z,l)
    # light_field.ipynb: alpha^B per (W m-2), irradiance in Einst h-1
    if alpha_units == "W":
        alpha = alpha / W_TO_EINST_H / EINST_H_TO_UMOL_S
    S = optics["chl"] * np.sum(alpha * E0 * w, axis=-1)
    Pmax = s["pbm"] * optics["chl"]
    return S, np.broadcast_to(Pmax, S.shape)


def physiology_cafe(s, optics, E0, w, ek_umol, spectral_factor=1.0,
                    osu_daylength=False):
    """CAFE physiology: phi_max(Ek) and saturation against PUR.

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.
    optics : dict
        Output of one of the ``optics_*`` functions.
    E0 : ndarray, shape (nt, nz, nl)
        Scalar irradiance [umol photons m-2 s-1 nm-1].
    w : ndarray, shape (nl,)
        Wavelength integration weights [nm].
    ek_umol : ndarray
        Ek(z) [umol photons m-2 s-1].
    spectral_factor : float, optional
        Constant in the spectral correction (1.3 in the C code). Default 1.
    osu_daylength : bool, optional
        Reproduce the C code's day-length units. Default False.

    Returns
    -------
    S : ndarray, shape (nt, nz)
        Light-limited rate [mg C m-3 h-1].
    Pmax : ndarray, shape (nt, nz)
        Light-saturated rate [mg C m-3 h-1].
    """
    aphi = optics["aphi"]
    abar = np.sum(aphi * w, axis=1) / np.sum(w)
    Q = np.sum(aphi * E0 * w, axis=-1)                          # umol photons m-3 s-1
    phimax = phimax_from_ek(ek_umol)
    ek_eff = ek_umol * spectral_factor / (daylength_days(s) if osu_daylength else 1.0)
    S = MGC_H_PER_UMOLC_S * phimax * Q
    Pmax = MGC_H_PER_UMOLC_S * phimax * abar * ek_eff
    return S, np.broadcast_to(Pmax, S.shape)


def physiology_wrm(s, optics, E0, w, wl, pmax_aph=None, phi_max=None):
    """WRMe physiology from Kd(490).

    ``S = 43.2 phi_max int(aph E0)``, ``Pmax = 12000 aph(440) P^aph_max``.

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.
    optics : dict
        Output of one of the ``optics_*`` functions.
    E0 : ndarray, shape (nt, nz, nl)
        Scalar irradiance [umol photons m-2 s-1 nm-1].
    w : ndarray, shape (nl,)
        Wavelength integration weights [nm].
    wl : ndarray
        Wavelengths [nm].
    pmax_aph : float, optional
        P^aph_max [mol C m-2 h-1]. Default: from Kd(490) (Eq. 13).
    phi_max : float, optional
        Maximum quantum yield. Default: from P^aph_max (Eq. 14).

    Returns
    -------
    S : ndarray, shape (nt, nz)
        Light-limited rate [mg C m-3 h-1].
    Pmax : ndarray, shape (nt, nz)
        Light-saturated rate [mg C m-3 h-1].
    phi_max : float
        Quantum yield used.
    pmax_aph : float
        P^aph_max used.
    kd490 : float
        Kd(490) [m-1].
    """
    kd490 = kd490_surface(s, optics, wl)
    P = pmax_aph440_est(kd490) if pmax_aph is None else pmax_aph
    phi = phi_max_est(P) if phi_max is None else phi_max
    aph = optics["aphi"]
    aph440 = np.array([np.interp(440, wl, row) for row in aph])
    # umol photons m-3 s-1
    Q = np.sum(aph * E0 * w, axis=-1)
    S = MGC_H_PER_UMOLC_S * max(phi, 0.0) * Q
    Pmax = 12000.0 * aph440 * P
    return S, np.broadcast_to(Pmax, S.shape), phi, P, kd490


def physiology_abpm(s, optics, E0, w, dt_h, phi_m=PHI_M, K_phi=K_PHI,
                    nu=NU):
    """AbPM physiology: production from the daily light dose at each depth.

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.
    optics : dict
        Output of one of the ``optics_*`` functions.
    E0 : ndarray, shape (nt, nz, nl)
        Scalar irradiance [umol photons m-2 s-1 nm-1].
    w : ndarray, shape (nl,)
        Wavelength integration weights [nm].
    dt_h : float
        Time step [h].
    phi_m : float, optional
        Maximum quantum yield. Default 0.06.
    K_phi : float, optional
        Half-saturation daily PAR [mol photons m-2 d-1]. Default 10.
    nu : float, optional
        Photoinhibition coefficient. Default 0.01.

    Returns
    -------
    P : ndarray, shape (nt, nz)
        Production [mg C m-3 h-1].
    phi : ndarray, shape (nz,)
        Quantum yield.
    par_day : ndarray, shape (nz,)
        Daily PAR at depth [mol photons m-2 d-1].
    """
    # umol photons m-3 s-1
    Q = np.sum(optics["aphi"] * E0 * w, axis=-1)
    # mol photons m-2 d-1
    par_day = np.sum(E0 * w, axis=-1).sum(axis=0) * dt_h * 3600e-6
    phi = quantum_yield(par_day, phi_m, K_phi, nu)
    return MGC_H_PER_UMOLC_S * phi * Q, phi, par_day


def nutrient_factor(s, depths, mode="cbpm"):
    """Nutrient (and temperature) stress factor that multiplies production.

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.
    depths : ndarray
        Depths [m].
    mode : {'cbpm', 'nitracline'}, optional
        CbPM2's f(nut, T) from observed against light-acclimated Chl:C, constant with
        depth (default), or a factor that rises towards 1 below the nitracline.

    Returns
    -------
    ndarray
        Factor in [0, 1] at `depths`.
    """
    dlh = daylight.daylength_hours(s["date"], s["lat"])
    k490 = kd490_morel_maritorena2001(s["chl"])
    zno3 = s.get("zno3") or 0.0
    out = cbpm2(s["chl"], s["bbp_443"], s["PAR"], k490, s["mld"], zno3, dlh,
                full_output=True)
    f0 = float(np.clip(out.get("nutTempFunc", 1.0), 0.0, 1.0))
    if mode == "cbpm":
        return np.full(depths.size, f0)
    if mode == "nitracline":
        if s.get("zno3") is None:
            raise ValueError("mode 'nitracline' needs the scenario's zno3")
        return f0 + (1 - f0) * np.exp(-0.075 * np.maximum(s["zno3"] - depths, 0.0))
    raise ValueError(mode)


SHAPES = {
    "exp": lambda x: -np.expm1(-x),
    "jassby": np.tanh,
    "cafe": lambda x: x * np.tanh(1.0 / np.maximum(x, 1e-12)),
}


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
def run(s, optics="psm", light="psm", physiology="psm", shape=None, nt=24,
        wavelengths=None, depths=None, zmax=None, spectral_factor=1.0,
        osu_daylength=False, alpha_units="umol", wl_rule="trapz", nutrient=None,
        nutrient_models=("cafe", "abpm")):
    """Daily, depth-integrated production from a combination of components.

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.
    optics : {'psm', 'cafe', 'abpm'}, optional
        Optics component. Default 'psm'.
    light : {'psm', 'cafe', 'abpm', 'wrm'}, optional
        Light component. Default 'psm'.
    physiology : {'psm', 'cafe', 'abpm', 'wrm'}, optional
        Physiology component. Default 'psm'.
    shape : {'exp', 'jassby', 'cafe'}, optional
        P-I shape. Default: the physiology's own.
    nt : int, optional
        Time steps. Default 24.
    wavelengths : ndarray, optional
        Wavelengths [nm]. Default ``config.wavelengths``.
    depths : ndarray, optional
        Depths [m]. Default ``config.depths``.
    zmax : None, 'zeu', 'zeu1' or float, optional
        Integrate the full grid (default), to the CAFE euphotic depth, to 1 % of
        surface daily PAR, or to a given depth.
    spectral_factor : float, optional
        CAFE spectral constant. Default 1.
    osu_daylength : bool, optional
        Reproduce CAFE's day-length units. Default False.
    alpha_units : {'umol', 'W'}, optional
        Units of the PSM alpha^B. Default 'umol'.
    wl_rule : {'trapz', 'psm'}, optional
        Wavelength weights (see `wl_weights`). Default 'trapz'.
    nutrient : {None, 'cbpm', 'nitracline'}, optional
        Nutrient factor (see `nutrient_factor`). Default None.
    nutrient_models : tuple of str, optional
        Physiologies the nutrient factor applies to. Default ('cafe', 'abpm').

    Returns
    -------
    dict
        ``PP`` [mg C m-2 d-1], the profiles ``P_z``, ``P_tz``, ``S``, ``Pmax``,
        ``E_par``, ``E0``, the optics, ``ek_umol``, ``zeu``, ``kdpar``, ``f_nut``,
        ``depths``, ``wavelengths``, ``shape`` and the ``settings`` used.
    """
    wl = config.wavelengths if wavelengths is None else np.asarray(wavelengths, float)
    depths = config.depths if depths is None else np.asarray(depths, float)
    w = wl_weights(wl, wl_rule)

    if optics == "psm":
        opt = optics_psm(s, wl, depths)
        ek, zeu, kdpar = cafe_photoacclimation(s, opt, wl, depths)
    elif optics == "cafe":
        o0 = cafe_iops(s["aph_443"], s["adg_443"], s["bbp_443"], s["bbp_s"], s["chl"],
                       s["sst"], wl)
        ek, zeu, kdpar = cafe_photoacclimation(s,
                                               dict(a=o0["a"][None], bb=o0["bb"][None]),
                                               wl, depths)
        opt = optics_cafe(s, wl, depths, ek, zeu)
    elif optics == "abpm":
        opt = optics_abpm(s, wl, depths)
        ek, zeu, kdpar = cafe_photoacclimation(s, opt, wl, depths)
    else:
        raise ValueError(optics)

    if light == "psm":
        E0, frac, dt_h = light_psm(s, opt, wl, depths, nt)
    elif light == "cafe":
        E0, frac, dt_h = light_cafe(s, opt, wl, depths, nt)
    elif light == "abpm":
        E0, frac, dt_h = light_abpm(s, opt, wl, depths, nt)
    elif light == "wrm":
        E0, frac, dt_h = light_wrm(s, opt, wl, depths, nt)
    else:
        raise ValueError(light)

    if physiology == "psm":
        S, Pmax = physiology_psm(s, opt, E0, w, alpha_units)
        shape = shape or "exp"
    elif physiology == "cafe":
        S, Pmax = physiology_cafe(s, opt, E0, w, ek, spectral_factor, osu_daylength)
        shape = shape or "cafe"
    elif physiology == "abpm":
        P_tz, phi_abpm, par_day = physiology_abpm(s, opt, E0, w, dt_h)
        S, Pmax, shape = P_tz, np.full(depths.size, np.nan), "daily"
    elif physiology == "wrm":
        S, Pmax, phi_wrm, pmax_aph_wrm, kd490_wrm = physiology_wrm(s, opt, E0, w, wl)
        shape = shape or "exp"
    else:
        raise ValueError(physiology)

    if physiology != "abpm":
        P_tz = Pmax * SHAPES[shape](S / Pmax)                  # mg C m-3 h-1
    f_nut = np.ones(depths.size)
    if nutrient is not None and physiology in nutrient_models:
        f_nut = nutrient_factor(s, depths, nutrient)
        P_tz = P_tz * f_nut
    # mg C m-3 d-1 (midpoint rule)
    P_z = P_tz.sum(axis=0) * dt_h
    E_par = np.sum(E0 * w, axis=-1)
    if zmax == "zeu":
        zmax = zeu
    elif zmax == "zeu490":     # WRM, Eq. 12: -ln(0.01)/Kd(490)
        zmax = euphotic_depth(kd490_surface(s, opt, wl))
    elif zmax == "zeu1":       # 1 % of surface daily PAR (AbPM, PSM convention)
        pd_ = E_par.sum(axis=0)
        zmax = float(np.interp(-np.log(0.01), -np.log(pd_ / pd_[0]), depths))
    zmax = depths[-1] if zmax is None else min(float(zmax), depths[-1])
    mask = depths <= zmax
    zz = np.append(depths[mask], zmax)
    PP = np.trapezoid(np.append(P_z[mask], np.interp(zmax, depths, P_z)), zz)
    settings = dict(optics=optics, light=light, physiology=physiology, shape=shape)
    return dict(PP=PP, P_z=P_z, P_tz=P_tz, S=S, Pmax=Pmax, E_par=E_par, E0=E0,
                frac=frac, dt_h=dt_h, optics=opt, ek_umol=ek, zeu=zeu, kdpar=kdpar,
                depths=depths, f_nut=f_nut, wavelengths=wl, shape=shape,
                settings=settings)


def factorial(s, models=("psm", "cafe"), optics_models=None, light_models=None,
              physiology_models=None, **kw):
    """Run every combination of optics, light and physiology.

    Each combination uses the physiology's native P-I shape. `models` sets all three
    lists unless a component's own list is given; WRM has no optics of its own (its
    constant-aph assumption is AbPM's).

    Parameters
    ----------
    s : dict
        Scenario from `scenario`.
    models : tuple of str, optional
        Components to combine. Default ('psm', 'cafe').
    optics_models, light_models, physiology_models : list of str, optional
        Override `models` for one component.
    **kw
        Passed to `run`.

    Returns
    -------
    DataFrame
        One row per combination with ``optics``, ``light``, ``physiology`` and ``PP``.
    """
    rows = []
    for o in (optics_models or [m for m in models if m != "wrm"]):
        for lt in (light_models or models):
            for p in (physiology_models or models):
                r = run(s, optics=o, light=lt, physiology=p, **kw)
                rows.append(dict(optics=o, light=lt, physiology=p, PP=r["PP"]))
    return pd.DataFrame(rows)
