"""
WRM: absorption-based, wavelength-resolved primary production model
(Mili, Lohrenz et al. 2026, J. Geophys. Res. Oceans, doi:10.1029/2025JC023977).

    PP(z,t) = aph(440) * P^aph_max * [1 - exp(-phi_max * (PUR(z,t)/mu) / P^aph_max)]   (Eq. 8)
    PUR(z,t) = integral_400^700 ahat_ph(l) Ed(l,z,t) dl,   ahat_ph = aph(l)/aph(440)         (Eq. 7)
    Ed(l,z)  = Ed(l,0) exp(-Kd(l) z)                                                    (Eq. 6)
    IPP      = integral_0^DL integral_0^Zeu PP dz dt,   Zeu = -ln(0.01)/Kd(490)          (Eqs. 11-12)

PP is in mol C m-3 h-1: aph(440) [m-1] * P^aph_max [mol C m-2 h-1]. mu = 0.8 converts
downwelling to scalar irradiance. The light-limited rate aph(440) * phi * PUR/mu equals
phi * integral(aph * Ed/mu), i.e. quantum yield times absorbed light, as in CAFE and AbPM;
the light-saturated rate is aph(440) * P^aph_max. Photoinhibition (beta) is dropped, as in
the paper. Absorption, P-E parameters and Kd are constant with depth.

WRM uses measured P-E parameters (Eqs. 2-4 convert them); WRMe, the satellite version,
estimates them from Kd(490) with the northern Gulf of Mexico fits:
    P^aph_max(est) = 0.0217 (1 - exp(-5.69 Kd(490)))                                    (Eq. 13)
    phi_max(est)   = -60.3 P^2 + 5.17 P - 0.00354,  P = P^aph_max(est)                  (Eq. 14)
Eq. 13 is a fit to four water-mass cluster means (estuary to outer shelf). In clear
oligotrophic water (Kd(490) ~ 0.02 m-1) it is an extrapolation and gives phi ~ 0.008.

Choices this module makes where the paper relies on measurements:
  * ahat_ph(l): the paper uses measured mean shapes; here `aph_shape` = "lee" (Lee et al.
    1998, anchored at aph(440); default), "bricaud" (needs chl), or an array on the grid.
  * Ed(l,0,t) = pi/2 * PAR/DL * sin(pi t/DL) * normalised ASTM spectrum (pp_models.light.spectra); the
    paper extrapolates midday measured irradiance with the same sinusoid. No surface loss by
    default (the measured Ed(0-) is already below the surface).
  * Kd(l) from Kd(490) with Austin & Petzold (1986) (the satellite version has only Kd(490));
    `kd_spectrum` overrides it with a measured or modelled Kd(l).

Units: PAR mol photons m-2 d-1; returns NPP in mg C m-2 d-1 (IPP in mol C m-2 d-1 with
full_output).
"""

import numpy as np

from ..astronomy.solar import daylength_days
from ..light.spectra import par_spectrum
from ..optics import phytoplankton
from . import cafe

from ..optics.attenuation import austin_petzold_1986

WAVELENGTHS = np.arange(400, 701, 5.0)
MU = 0.8


# --------------------------------------------------------------------------------------
# P-E parameter conversions (Eqs. 2-4) and the WRMe estimates (Eqs. 13-14)
# --------------------------------------------------------------------------------------
def pmax_b_platt(ps_b, alpha_b, beta_b):
    """Eq. 2: light-saturated P^B_max from the Platt et al. (1980) fit parameters."""
    if beta_b <= 0:
        return ps_b
    return ps_b * (alpha_b / (alpha_b + beta_b)) * (beta_b / (alpha_b + beta_b)) ** (beta_b / alpha_b)


def pmax_aph440(chl, pmax_b, aph440):
    """Eq. 3: P^aph_max [mol C m-2 h-1] from Chl [mg m-3], P^B_max [mg C mg Chl-1 h-1], aph(440)."""
    return chl * pmax_b / aph440 / 12000.0


def phi_max_from_alpha(alpha_b, aph_star, Eps=None, wavelengths=WAVELENGTHS):
    """Eq. 4: phi_max [mol C (mol quanta)-1] from alpha^B [mg C mg Chl-1 (mol quanta m-2)-1]
    and the Chl-specific absorption a*ph(l) [m2 mg Chl-1], weighted by the incubator spectrum
    Eps(l) (flat if not given)."""
    Eps = np.ones_like(np.asarray(aph_star, float)) if Eps is None else Eps
    abar = np.trapezoid(Eps * aph_star, wavelengths) / np.trapezoid(Eps, wavelengths)
    return alpha_b / abar / 12000.0


def pmax_aph440_est(kd490):
    """Eq. 13 [mol C m-2 h-1]."""
    return 0.0217 * (1 - np.exp(-5.69 * kd490))


def phi_max_est(pmax_aph):
    """Eq. 14 [mol C (mol quanta)-1]."""
    return -60.3 * pmax_aph ** 2 + 5.17 * pmax_aph - 0.00354


def euphotic_depth(kd490):
    """Eq. 12: depth of 1 % light from Kd(490) (natural log)."""
    return -np.log(0.01) / kd490


# --------------------------------------------------------------------------------------
# Optics
# --------------------------------------------------------------------------------------
def aph_relative(aph440, wavelengths=WAVELENGTHS, shape="lee", chl=None):
    """ahat_ph(l) = aph(l)/aph(440)."""
    wl = np.asarray(wavelengths, float)
    if isinstance(shape, str) and shape == "lee":
        a0 = np.interp(wl, phytoplankton.LEE_WL, phytoplankton.LEE_A0)
        a1 = np.interp(wl, phytoplankton.LEE_WL, phytoplankton.LEE_A1)
        return np.maximum(a0 + a1 * np.log(aph440), 0.0)
    if isinstance(shape, str) and shape == "bricaud":
        if chl is None:
            raise ValueError("aph_shape='bricaud' needs chl")
        s = cafe.aphi_spectrum(1.0, chl, wl)
        return s / np.interp(440, wl, s)
    shp = np.asarray(shape, float)
    return shp / np.interp(440, wl, shp)


def kd_from_kd490(kd490, wavelengths=WAVELENGTHS):
    """Kd(l) [m-1] from Kd(490) with Austin & Petzold (1986)."""
    return austin_petzold_1986(np.asarray(wavelengths, float), kd490)


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
def wrm(PAR, aph440, kd490, lat, yd, pmax_aph=None, phi_max=None, mu=MU, aph_shape="lee",
        chl=None, kd_spectrum=None, surface_loss=0.0, nt=24, dz=0.25,
        wavelengths=WAVELENGTHS, full_output=False):
    """Daily NPP [mg C m-2 d-1] from the WRM (pmax_aph and phi_max given) or the WRMe
    (left as None: estimated from Kd(490) with Eqs. 13-14)."""
    if PAR <= 0:
        return dict(NPP=0.0, IPP=0.0) if full_output else 0.0
    if not (aph440 > 0 and kd490 > 0):
        return dict(NPP=np.nan, IPP=np.nan) if full_output else np.nan
    if pmax_aph is None:
        pmax_aph = pmax_aph440_est(kd490)
    if phi_max is None:
        phi_max = phi_max_est(pmax_aph)
    if phi_max <= 0 or pmax_aph <= 0:
        return dict(NPP=np.nan, IPP=np.nan) if full_output else np.nan
    wl = np.asarray(wavelengths, float)
    DL = daylength_days(lat, yd) * 24.0
    if DL <= 0:
        return dict(NPP=0.0, IPP=0.0) if full_output else 0.0

    ahat = aph_relative(aph440, wl, aph_shape, chl)
    Kd = kd_from_kd490(kd490, wl) if kd_spectrum is None else np.asarray(kd_spectrum, float)
    zeu = euphotic_depth(kd490)
    z = np.arange(0, zeu + dz / 2, dz)
    z[-1] = min(z[-1], zeu)

    frac = (np.arange(nt) + 0.5) / nt                               # midpoints of the photoperiod
    dt = DL / nt                                                    # h
    Ed0 = np.pi / 2 * PAR * (1 - surface_loss) / DL * np.sin(np.pi * frac)   # mol m-2 h-1
    shape_z = np.exp(-np.outer(z, Kd)) * par_spectrum(wl)        # (z, l), per unit Ed0
    pur_z = np.trapezoid(ahat * shape_z, wl, axis=1)                 # PUR per unit Ed0
    par_z = np.trapezoid(shape_z, wl, axis=1)
    PUR = Ed0[:, None] * pur_z[None, :]                              # (t, z) mol m-2 h-1
    pp_tz = aph440 * pmax_aph * (1 - np.exp(-phi_max * (PUR / mu) / pmax_aph))   # mol C m-3 h-1
    pp_z = pp_tz.sum(axis=0) * dt                                    # mol C m-3 d-1
    IPP = np.trapezoid(pp_z, z)                                      # mol C m-2 d-1
    if not full_output:
        return float(IPP * 12000.0)
    return dict(NPP=float(IPP * 12000.0), IPP=float(IPP), z=z, pp_z=pp_z, pp_tz=pp_tz,
                PUR=PUR, PAR_z=Ed0[:, None] * par_z[None, :], zeu=zeu, Kd=Kd, ahat=ahat,
                pmax_aph=pmax_aph, phi_max=phi_max, DL=DL, frac=frac, wavelengths=wl,
                Ek_pur=pmax_aph / phi_max * mu)


def wim(PAR, chl, kpar, lat, yd, pmax_b, alpha_b, mu=MU, nt=24, dz=0.25, zeu=None, full_output=False):
    """Eq. 9, the wavelength-integrated, Chl-based comparison model (WIM-constK form):
    PAR(z,t) = PAR(0,t) exp(-K_PAR z). alpha_b in mg C mg Chl-1 (mol quanta m-2)-1."""
    if PAR <= 0:
        return dict(NPP=0.0) if full_output else 0.0
    DL = daylength_days(lat, yd) * 24.0
    zeu = -np.log(0.01) / kpar if zeu is None else zeu
    z = np.arange(0, zeu + dz / 2, dz)
    z[-1] = min(z[-1], zeu)
    frac = (np.arange(nt) + 0.5) / nt
    E = np.pi / 2 * PAR / DL * np.sin(np.pi * frac)[:, None] * np.exp(-kpar * z)[None, :]
    pp_tz = chl * pmax_b * (1 - np.exp(-alpha_b * (E / mu) / pmax_b)) / 12000.0    # mol C m-3 h-1
    pp_z = pp_tz.sum(axis=0) * DL / nt
    IPP = np.trapezoid(pp_z, z)
    return dict(NPP=float(IPP * 12000), IPP=float(IPP), z=z, pp_z=pp_z) if full_output else float(IPP * 12000)
