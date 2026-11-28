"""WRM absorption-based, wavelength-resolved primary production model.

WRM: absorption-based, wavelength-resolved primary production model
(Mili, Lohrenz et al. 2026, J. Geophys. Res. Oceans, doi:10.1029/2025JC023977).

    PP(z,t)  = aph(440) P^aph_max [1 - exp(-phi_max (PUR(z,t)/mu) / P^aph_max)]  (Eq. 8)
    PUR(z,t) = integral_400^700 ahat_ph(l) Ed(l,z,t) dl                         (Eq. 7)
    ahat_ph  = aph(l)/aph(440)
    Ed(l,z)  = Ed(l,0) exp(-Kd(l) z)                                            (Eq. 6)
    IPP      = integral_0^DL integral_0^Zeu PP dz dt                       (Eqs. 11-12)
    Zeu      = -ln(0.01)/Kd(490)

PP is in mol C m-3 h-1: aph(440) [m-1] * P^aph_max [mol C m-2 h-1]. mu = 0.8 converts
downwelling to scalar irradiance. The light-limited rate aph(440) * phi * PUR/mu equals
phi * integral(aph * Ed/mu), i.e. quantum yield times absorbed light, as in CAFE and
AbPM; the light-saturated rate is aph(440) * P^aph_max. Photoinhibition (beta) is
dropped, as in the paper. Absorption, P-E parameters and Kd are constant with depth.

WRM uses measured P-E parameters (Eqs. 2-4 convert them); WRMe, the satellite version,
estimates them from Kd(490) with the northern Gulf of Mexico fits:
    P^aph_max(est) = 0.0217 (1 - exp(-5.69 Kd(490)))                            (Eq. 13)
    phi_max(est)   = -60.3 P^2 + 5.17 P - 0.00354,  P = P^aph_max(est)          (Eq. 14)
Eq. 13 is a fit to four water-mass cluster means (estuary to outer shelf). In clear
oligotrophic water (Kd(490) ~ 0.02 m-1) it is an extrapolation and gives phi ~ 0.008.

Choices this module makes where the paper relies on measurements:
  * ahat_ph(l): the paper uses measured mean shapes; here `aph_shape` = "lee" (Lee et
    al. 1998, anchored at aph(440); default), "bricaud" (needs chl), or an array on the
    grid.
  * Ed(l,0,t) = pi/2 * PAR/DL * sin(pi t/DL) * normalised ASTM spectrum
    (satpp.light.spectra); the paper extrapolates midday measured irradiance
    with the same sinusoid. No surface loss by default (the measured Ed(0-) is already
    below the surface).
  * Kd(l) from Kd(490) with Austin & Petzold (1986) (the satellite version has only
    Kd(490)); `kd_spectrum` overrides it with a measured or modelled Kd(l).

Units: PAR mol photons m-2 d-1; returns NPP in mg C m-2 d-1 (IPP in mol C m-2 d-1 with
full_output).
"""

import numpy as np

from ..astronomy.solar import daylength_days
from ..light.spectra import par_spectrum
from ..optics import phytoplankton
from ..optics.attenuation import austin_petzold_1986
from .cafe import aphi_spectrum

WAVELENGTHS = np.arange(400, 701, 5.0)
MU = 0.8


# --------------------------------------------------------------------------------------
# P-E parameter conversions (Eqs. 2-4) and the WRMe estimates (Eqs. 13-14)
# --------------------------------------------------------------------------------------
def pmax_b_platt(ps_b, alpha_b, beta_b):
    """Light-saturated P^B_max from the Platt et al. (1980) fit (Eq. 2).

    Parameters
    ----------
    ps_b : float
        P^B_s, the rate without photoinhibition.
    alpha_b : float
        Initial slope alpha^B.
    beta_b : float
        Photoinhibition parameter beta^B; P^B_s is returned when it is not positive.

    Returns
    -------
    float
        P^B_max, in the units of `ps_b`.
    """
    if beta_b <= 0:
        return ps_b
    return (ps_b * (alpha_b / (alpha_b + beta_b))
            * (beta_b / (alpha_b + beta_b)) ** (beta_b / alpha_b))


def pmax_aph440(chl, pmax_b, aph440):
    """Absorption-specific maximum rate P^aph_max (Eq. 3).

    Parameters
    ----------
    chl : float
        Chl [mg m-3].
    pmax_b : float
        P^B_max [mg C (mg Chl)-1 h-1].
    aph440 : float
        Phytoplankton absorption at 440 nm [m-1].

    Returns
    -------
    float
        P^aph_max [mol C m-2 h-1].
    """
    return chl * pmax_b / aph440 / 12000.0


def phi_max_from_alpha(alpha_b, aph_star, Eps=None, wavelengths=WAVELENGTHS):
    """Maximum quantum yield from alpha^B and the Chl-specific absorption (Eq. 4).

    Parameters
    ----------
    alpha_b : float
        Initial slope [mg C (mg Chl)-1 (mol photons m-2)-1].
    aph_star : array_like
        Chl-specific absorption a*ph(l) [m2 (mg Chl)-1].
    Eps : array_like, optional
        Incubator light spectrum used as weights. Default flat.
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 400-700 nm at 5 nm.

    Returns
    -------
    float
        phi_max [mol C (mol photons)-1].
    """
    Eps = np.ones_like(np.asarray(aph_star, float)) if Eps is None else Eps
    abar = np.trapezoid(Eps * aph_star, wavelengths) / np.trapezoid(Eps, wavelengths)
    return alpha_b / abar / 12000.0


def pmax_aph440_est(kd490):
    """P^aph_max estimated from Kd(490) (Eq. 13).

    Parameters
    ----------
    kd490 : float or array_like
        Kd(490) [m-1].

    Returns
    -------
    float or ndarray
        P^aph_max [mol C m-2 h-1].
    """
    return 0.0217 * (1 - np.exp(-5.69 * kd490))


def phi_max_est(pmax_aph):
    """phi_max estimated from P^aph_max (Eq. 14).

    Parameters
    ----------
    pmax_aph : float or array_like
        P^aph_max [mol C m-2 h-1].

    Returns
    -------
    float or ndarray
        phi_max [mol C (mol photons)-1].
    """
    return -60.3 * pmax_aph ** 2 + 5.17 * pmax_aph - 0.00354


def euphotic_depth(kd490):
    """Depth of 1 % light from Kd(490), natural log (Eq. 12).

    Parameters
    ----------
    kd490 : float or array_like
        Kd(490) [m-1].

    Returns
    -------
    float or ndarray
        Euphotic depth [m].
    """
    return -np.log(0.01) / kd490


# --------------------------------------------------------------------------------------
# Optics
# --------------------------------------------------------------------------------------
def aph_relative(aph440, wavelengths=WAVELENGTHS, shape="lee", chl=None):
    """Relative phytoplankton absorption spectrum, aph(l) / aph(440).

    Parameters
    ----------
    aph440 : float
        Phytoplankton absorption at 440 nm [m-1].
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 400-700 nm at 5 nm.
    shape : {'lee', 'bricaud'} or array_like, optional
        Lee et al. (1998) shape (default), the Chl-dependent Bricaud shape, or a
        spectrum on `wavelengths`.
    chl : float, optional
        Chl [mg m-3], needed for 'bricaud'.

    Returns
    -------
    ndarray
        aph(l) / aph(440).
    """
    wl = np.asarray(wavelengths, float)
    if isinstance(shape, str) and shape == "lee":
        a0 = np.interp(wl, phytoplankton.LEE_WL, phytoplankton.LEE_A0)
        a1 = np.interp(wl, phytoplankton.LEE_WL, phytoplankton.LEE_A1)
        return np.maximum(a0 + a1 * np.log(aph440), 0.0)
    if isinstance(shape, str) and shape == "bricaud":
        if chl is None:
            raise ValueError("aph_shape='bricaud' needs chl")
        s = aphi_spectrum(1.0, chl, wl)
        return s / np.interp(440, wl, s)
    shp = np.asarray(shape, float)
    return shp / np.interp(440, wl, shp)


def kd_from_kd490(kd490, wavelengths=WAVELENGTHS):
    """Spectral Kd from Kd(490) with Austin & Petzold (1986).

    Parameters
    ----------
    kd490 : float
        Kd(490) [m-1].
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 400-700 nm at 5 nm.

    Returns
    -------
    ndarray
        Kd [m-1].
    """
    return austin_petzold_1986(np.asarray(wavelengths, float), kd490)


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
def wrm(PAR, aph440, kd490, lat, yd, pmax_aph=None, phi_max=None, mu=MU,
        aph_shape="lee", chl=None, kd_spectrum=None, surface_loss=0.0, nt=24, dz=0.25,
        wavelengths=WAVELENGTHS, full_output=False):
    """Daily NPP of the wavelength-resolved model WRM or its empirical form WRMe.

    With `pmax_aph` and `phi_max` given this is the WRM; left as None they are
    estimated from Kd(490) with Eqs. 13-14 (WRMe).

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    aph440 : float
        Phytoplankton absorption at 440 nm [m-1].
    kd490 : float
        Kd(490) [m-1].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    pmax_aph : float, optional
        P^aph_max [mol C m-2 h-1].
    phi_max : float, optional
        Maximum quantum yield [mol C (mol photons)-1].
    mu : float, optional
        Mean cosine. Default 0.8.
    aph_shape : {'lee', 'bricaud'} or array_like, optional
        Shape of aph(l) (see `aph_relative`). Default 'lee'.
    chl : float, optional
        Chl [mg m-3], needed for the 'bricaud' shape.
    kd_spectrum : array_like, optional
        Kd(l) [m-1]. Default: from Kd(490).
    surface_loss : float, optional
        Fraction of PAR lost at the surface. Default 0.
    nt : int, optional
        Time steps over the day. Default 24.
    dz : float, optional
        Depth step [m]. Default 0.25.
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 400-700 nm at 5 nm.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP`` and ``IPP``
        [mol C m-2 d-1], ``z``, ``pp_z``, ``pp_tz``, ``PAR_z``, ``PUR``, ``Kd``,
        ``ahat``, ``pmax_aph``, ``phi_max``, ``Ek_pur``, ``zeu`` and ``DL``.
    """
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
    Kd = kd_from_kd490(kd490,
                       wl) if kd_spectrum is None else np.asarray(kd_spectrum, float)
    zeu = euphotic_depth(kd490)
    z = np.arange(0, zeu + dz / 2, dz)
    z[-1] = min(z[-1], zeu)

    # midpoints of the photoperiod
    frac = (np.arange(nt) + 0.5) / nt
    dt = DL / nt                                                    # h
    # mol m-2 h-1
    Ed0 = np.pi / 2 * PAR * (1 - surface_loss) / DL * np.sin(np.pi * frac)
    shape_z = np.exp(-np.outer(z, Kd)) * par_spectrum(wl)        # (z, l), per unit Ed0
    pur_z = np.trapezoid(ahat * shape_z, wl, axis=1)                 # PUR per unit Ed0
    par_z = np.trapezoid(shape_z, wl, axis=1)
    # (t, z) mol m-2 h-1
    PUR = Ed0[:, None] * pur_z[None, :]
    # mol C m-3 h-1
    pp_tz = aph440 * pmax_aph * (1 - np.exp(-phi_max * (PUR / mu) / pmax_aph))
    pp_z = pp_tz.sum(axis=0) * dt                                    # mol C m-3 d-1
    IPP = np.trapezoid(pp_z, z)                                      # mol C m-2 d-1
    if not full_output:
        return float(IPP * 12000.0)
    return dict(NPP=float(IPP * 12000.0), IPP=float(IPP), z=z, pp_z=pp_z, pp_tz=pp_tz,
                PUR=PUR, PAR_z=Ed0[:, None] * par_z[None, :], zeu=zeu, Kd=Kd, ahat=ahat,
                pmax_aph=pmax_aph, phi_max=phi_max, DL=DL, frac=frac, wavelengths=wl,
                Ek_pur=pmax_aph / phi_max * mu)


def wim(PAR, chl, kpar, lat, yd, pmax_b, alpha_b, mu=MU, nt=24, dz=0.25, zeu=None,
        full_output=False):
    """Wavelength-integrated, Chl-based comparison model (Eq. 9, WIM-constK).

    ``PAR(z, t) = PAR(0, t) exp(-K_PAR z)``.

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    kpar : float
        K_PAR [m-1].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    pmax_b : float
        P^B_max [mg C (mg Chl)-1 h-1].
    alpha_b : float
        Initial slope [mg C (mg Chl)-1 (mol photons m-2)-1].
    mu : float, optional
        Mean cosine. Default 0.8.
    nt : int, optional
        Time steps over the day. Default 24.
    dz : float, optional
        Depth step [m]. Default 0.25.
    zeu : float, optional
        Euphotic depth [m]. Default ln(100) / K_PAR.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP`` and
        ``IPP`` [mol C m-2 d-1], ``z`` and ``pp_z``.
    """
    if PAR <= 0:
        return dict(NPP=0.0) if full_output else 0.0
    DL = daylength_days(lat, yd) * 24.0
    zeu = -np.log(0.01) / kpar if zeu is None else zeu
    z = np.arange(0, zeu + dz / 2, dz)
    z[-1] = min(z[-1], zeu)
    frac = (np.arange(nt) + 0.5) / nt
    E = np.pi / 2 * PAR / DL * np.sin(np.pi * frac)[:,
                                                    None] * np.exp(-kpar * z)[None, :]
    # mol C m-3 h-1
    pp_tz = chl * pmax_b * (1 - np.exp(-alpha_b * (E / mu) / pmax_b)) / 12000.0
    pp_z = pp_tz.sum(axis=0) * DL / nt
    IPP = np.trapezoid(pp_z, z)
    return dict(NPP=float(IPP * 12000), IPP=float(IPP), z=z,
                pp_z=pp_z) if full_output else float(IPP * 12000)
