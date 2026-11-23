"""JRC spectral model for the Mauritanian upwelling of Hoepffner et al. (1994).

Hoepffner, Barker, Nykjaer, Sturm, Bricaud & Estrada (1994) adapted the
Platt & Sathyendranath (1988) spectral model at the EC Joint Research Centre for the
coastal upwelling off Mauritania (17-23° N), from CZCS chlorophyll. The same
formalism, with province parameters for the global ocean, became the JRC global model
(Mélin & Hoepffner 2004, 2011). Production is (their Eq. 1)

    P(z, t) = B(z) P^B_m [1 - exp(-α^B I(z, t) / P^B_m)]

with the light spectrally resolved from 400 to 700 nm and the light-limited slope
weighted by the phytoplankton absorption spectrum, as in the PSM.

Optics (Eqs. 6-9), Prieur & Sathyendranath (1981) and Sathyendranath & Platt (1988):

    K(λ)     = [a_t(λ) + b_bt(λ)] / μ,   μ the mean cosine of direct and diffuse light
    a_t      = a_w + a_ph + a_y,          a_y(440) = 0.2 a_t(440), slope 0.014 nm-1
    a_ph(λ)  = B 0.355 / (6.103 + B) a*'_ph(λ)       (a*'_ph normalised at 440 nm)
    b_ph(λ)  = [a_ph(550) + 0.12 B^0.63] - a_ph(λ)
    b_bt     = 0.5 b_w + 0.01 b_ph

Provinces (their Table 1, Fig. 4), with P^B_m in mg C (mg Chl)-1 h-1 and α^B in
mg C (mg Chl)-1 h-1 (W m-2)-1:

    1  coast to the 50 m isobath (turbid, Case 2)   uniform     P^B_m 1.5  α^B 0.03
    2  shelf break, 50-200 m                          uniform     P^B_m 7.3  α^B 0.07
    3  slope, 200-2000 m                              uniform     P^B_m 7.3  α^B 0.07
    4  offshore north of Cape Blanc                   Gaussian    P^B_m 4.5  α^B 0.05
                                                      z_m = 85 m, σ = 18 m, ρ = 2.3
    5  offshore south of Cape Blanc                   uniform     P^B_m 4.5  α^B 0.05

ρ is the ratio of the Gaussian peak height to the background Chl, so
B(z) = B_0 [1 + ρ exp(-(z - z_m)^2 / 2σ^2)], with B_0 set by the surface Chl.

Choices this module makes where the paper does not give the detail:
  * Surface light is the PSM clear-sky model (Bird 1984) scaled to the daily PAR. The
    paper used Gregg & Carder (1990) with the province atmospheres of Table 1
    (airmass type, wind, humidity, visibility), which only change the surface
    spectrum and its direct-diffuse split.
  * a*'_ph(λ) is the Prieur & Sathyendranath (1981) shape used for Smyth et al.
    (2005), and water absorption and scattering are those of the PSM.
  * The column is integrated to 250 m or the bottom of the profile, with 12 time steps
    between sunrise and sunset.

Hoepffner, N., Barker, T., Nykjaer, L., Sturm, B., Bricaud, A. & Estrada, M. (1994).
Use of an analytical model to determine the primary production from satellite data in
a coastal upwelling environment. Oceanol. Acta 17, 431-442.

Units: PAR mol photons m-2 d-1, Chl mg m-3. Returns mg C m-2 d-1.
"""
import datetime as dt

import numpy as np

from .. import config
from ..astronomy import daylight
from ..light import surface
from ..optics import water
from . import smyth05
from .psm import ALPHA_FACTOR

PROVINCES = {
    1: dict(pbm=1.5, alpha=0.03, profile=None),
    2: dict(pbm=7.3, alpha=0.07, profile=None),
    3: dict(pbm=7.3, alpha=0.07, profile=None),
    4: dict(pbm=4.5, alpha=0.05, profile=(85.0, 18.0, 2.3)),
    5: dict(pbm=4.5, alpha=0.05, profile=None),
}


def chl_profile(chl, z, province=5):
    """Chl profile of a province.

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    z : array_like
        Depths [m].
    province : int, optional
        Province 1-5. Default 5.

    Returns
    -------
    ndarray
        B(z) [mg m-3].
    """
    z = np.asarray(z, float)
    prof = PROVINCES[province]["profile"]
    if prof is None:
        return np.full(z.shape, float(chl))
    zm, sig, rho = prof
    shape = 1 + rho * np.exp(-((z - zm) ** 2) / (2 * sig**2))
    b0 = chl / (1 + rho * np.exp(-(zm**2) / (2 * sig**2)))
    return b0 * shape


def iops(B, wavelengths):
    """Absorption and backscattering, Eqs. (7)-(9).

    Parameters
    ----------
    B : array_like
        Chl [mg m-3], shape (nz,).
    wavelengths : array_like
        Wavelengths [nm].

    Returns
    -------
    a_ph, a_t, b_bt : ndarray
        Shape (nz, nl) [m-1].
    """
    wl = np.asarray(wavelengths, float)
    B = np.atleast_1d(np.asarray(B, float))[:, None]
    w = water.all(wavelengths=wl)
    shape = np.interp(wl, smyth05._WL5, smyth05.ACHL)
    aph = B * 0.355 / (6.103 + B) * shape
    i440 = np.argmin(np.abs(wl - 440.0))
    ay440 = 0.25 * (w["aw"][i440] + aph[:, i440])          # a_y = 0.2 a_t at 440 nm
    at = w["aw"] + aph + ay440[:, None] * w["ay"]
    aph550 = B[:, 0] * 0.355 / (6.103 + B[:, 0]) * np.interp(550.0, wl, shape)
    bph = np.maximum((aph550 + 0.12 * B[:, 0] ** 0.63)[:, None] - aph, 0.0)
    bbt = 0.5 * w["bw"] + 0.01 * bph
    return aph, at, bbt


def hoepffner94(PAR, chl, lat, yd, province=5, steps=12, dz=0.5, zmax=250.0,
                full_output=False):
    """Daily column NPP in a Mauritanian upwelling province.

    Parameters
    ----------
    PAR : float
        Daily PAR [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of year.
    province : int, optional
        Province 1-5 (see the module docstring). Default 5, offshore south of Cape
        Blanc.
    steps : int, optional
        Time steps between sunrise and sunset. Default 12.
    dz : float, optional
        Depth step [m].
    zmax : float, optional
        Deepest depth [m].
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP``, ``z``,
        ``chl_z``, ``pp_z`` [mg C m-3 d-1], ``K`` (noon, nz x nl) and ``zeu``.
    """
    if not (PAR > 0 and chl > 0):
        return dict(NPP=0.0) if full_output else 0.0
    p = PROVINCES[province]
    wl = np.asarray(config.wavelengths, float)
    dl = water.all(wavelengths=wl)["d_lambda"]
    z = np.arange(0.0, zmax + dz / 2, dz)
    B = chl_profile(chl, z, province)
    aph, at, bbt = iops(B, wl)
    alpha = p["alpha"] * ALPHA_FACTOR["W"] * aph / aph.mean(axis=1)[:, None]
    date = dt.datetime(2020, 1, 1) + dt.timedelta(days=int(yd) - 1)
    times, dt_h = daylight.time_midpoints(date, lat, steps)
    pp_z = np.zeros(z.size)
    K_noon, par_noon = None, None
    for t in times:
        irs = surface.instant(t, lat, PAR, wavelengths=wl)
        if irs["i_zero"] <= 0:
            continue
        zen = np.rad2deg(daylight.zenith(t, lat))
        zenw = np.arcsin(np.sin(np.deg2rad(zen)) / 1.333)
        I0 = irs["direct"] + irs["diffuse"]
        mu = (irs["direct"] * np.cos(zenw) + irs["diffuse"] * 0.831) / I0
        K = (at + bbt) / mu
        tau = np.vstack([np.zeros(wl.size), np.cumsum(K[:-1] * dz, axis=0)])
        Ez = I0 * np.exp(-tau) / mu                       # scalar irradiance
        i_alpha = np.sum(dl * alpha * Ez, axis=1)
        pp_z += B * p["pbm"] * (1 - np.exp(-i_alpha / p["pbm"])) * dt_h
        if K_noon is None or abs(t.hour + t.minute / 60 - 12) < 1:
            K_noon, par_noon = K, np.sum(dl * I0 * np.exp(-tau), axis=1)
    npp = float(np.trapezoid(pp_z, z))
    if full_output:
        zeu = float(np.interp(-np.log(0.01), -np.log(par_noon / par_noon[0]), z))
        return dict(NPP=npp, z=z, chl_z=B, pp_z=pp_z, K=K_noon, zeu=zeu)
    return npp
