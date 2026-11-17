"""Ondrusek et al. (2001) spectral model for the North Pacific Subtropical Gyre.

Full spectral model for the North Pacific Subtropical Gyre of Ondrusek, Bidigare, Waters
& Karl (2001, Deep-Sea Res. II 48, 1837-1863), developed at Station ALOHA (HOT):

    P(z,t) = 12000 phi(z,t) E_a(z,t)                  mg C m-3 h-1           (Eq. 1)
    phi    = phi_max (E_k / E_PAR) tanh(E_PAR / E_k)                         (Eq. 2)
             (Jassby & Platt; Bidigare 1992)
    E_a    = integral a_ph(l) E(l,z,t) dl              absorbed quanta
    phi_max = 0.030 mol C (mol quanta)-1 (default; 0.026 +- 0.009 measured)
    10 time steps 06:00-20:00, depths every 5 m to 200 m
So P = 12000 phi_max (E_a/E_PAR) E_k tanh(E_PAR/E_k): absorbed-light-limited at low
light, saturating at 12000 phi_max abar E_k.

E_k options:
  * "table" (default here): the depth x time-of-day E_k of Table 3 (umol m-2 s-1; 442 at
    the surface at 13:00, 28 at 100 m late afternoon), bilinear in depth and local time.
    The paper's default instead used the Waters et al. (1994) E_k/E_PAR function, whose
    coefficients are not given in the paper; Table 3 performed as well (Table 2).
  * "chl": E_k from surface Chl, Table 1 regression E_k = -1671 Chl + 562
    (photosynthetron), adjusted in situ with E_k,is = 0.463 E_k - 27.938; constant in
    depth and time.
  * a number: constant E_k.
Chl(z): uniform, or the Gaussian of Eq. 5 b(z) = b0 + h/(sigma sqrt(2 pi))
exp(-(z-zm)^2/(2 sigma^2)) with user parameters (the monthly HOT means are shown only
graphically in Fig. 6).
Light and absorption: Bricaud aph and Case-1 Kd (pp_models.optics.case1) in place of the
5S + two-stream code; E_PAR is downwelling PAR in umol m-2 s-1.
Units: PAR mol photons m-2 d-1. Returns mg C m-2 d-1.
"""
import numpy as np

from ..astronomy.solar import daylength_hours, solar_cosine
from ..chlorophyll.profiles import shifted_gaussian
from ..light.spectra import par_spectrum
from ..light.underwater import refracted_mu
from ..optics import case1
from ..optics.case1 import WAVELENGTHS
from ..optics.phytoplankton import bricaud_astar

PHI_MAX = 0.030
EK_DEPTH = np.array([0, 30, 45, 75, 100, 200], float)
EK_TIME = np.array([8.75, 10.50, 12.42, 13.00, 14.58, 16.75, 18.00, 18.58])
EK_TABLE = np.array([[174, 251, 392, 442, 289, 177, 171, 94],
                     [130, 188, 293, 331, 216, 132, 128, 71],
                     [119, 172, 268, 302, 197, 121, 117, 65],
                     [61, 89, 138, 156, 102, 62, 60, 33],
                     [52, 76, 118, 133, 86, 53, 51, 28],
                     [20, 28, 44, 50, 32, 20, 19, 10]], float)


def ek_table(z, hour):
    """Ek from the depth x hour table of Ondrusek et al. (2001, Table 3).

    Bilinear interpolation, clamped at the edges of the table.

    Parameters
    ----------
    z : float or array_like
        Depth [m].
    hour : float
        Local time [h].

    Returns
    -------
    float or ndarray
        Ek [umol photons m-2 s-1].
    """
    hour = np.clip(hour, EK_TIME[0], EK_TIME[-1])
    col = np.array([np.interp(hour, EK_TIME, row) for row in EK_TABLE])
    return np.interp(z, EK_DEPTH, col)


def ek_chl(chl):
    """Ek from Chl (regression of Ondrusek et al. 2001), at least 5.

    Parameters
    ----------
    chl : float
        Chl [mg m-3].

    Returns
    -------
    float
        Ek [umol photons m-2 s-1].
    """
    return max(0.463 * (-1671 * chl + 562) - 27.938, 5.0)


def gaussian_chl(z, b0, h, sigma, zm):
    """Shifted-Gaussian Chl profile in this module's argument order.

    Parameters
    ----------
    z : float or array_like
        Depth [m].
    b0 : float
        Background Chl [mg m-3].
    h : float
        Chl in the peak [mg m-2].
    sigma : float
        Width of the peak [m].
    zm : float
        Depth of the peak [m].

    Returns
    -------
    float or ndarray
        Chl [mg m-3].
    """
    return shifted_gaussian(z, b0, zm, h, sigma)


def ondrusek01(PAR, chl, lat, yd, phi_max=PHI_MAX, ek="table", chl_profile=None,
               sst=24.0, nt=10, dz=5.0, zmax=200.0, full_output=False):
    """Daily NPP of the quantum-yield model of Ondrusek et al. (2001).

    ``P = 12000 phi_max (Ek / E) tanh(E / Ek) E_absorbed``, in 10 steps over the
    day.

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    phi_max : float, optional
        Maximum quantum yield [mol C (mol photons)-1]. Default 0.030.
    ek : {'table', 'chl'} or float, optional
        Ek from the depth x hour table (default), from Chl, or a constant
        [umol photons m-2 s-1].
    chl_profile : ndarray, optional
        Chl [mg m-3] on the depth grid. Default uniform.
    sst : float, optional
        Temperature for seawater scattering [degrees C]. Default 24.
    nt : int, optional
        Time steps over the day. Default 10.
    dz : float, optional
        Depth step [m]. Default 5.
    zmax : float, optional
        Deepest depth [m]. Default 200.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP`` and
        ``z``, ``chl_z``, ``pp_z`` and ``DL``.
    """
    DL = daylength_hours(lat, yd)
    if PAR <= 0 or DL <= 0:
        return dict(NPP=0.0) if full_output else 0.0
    wl = WAVELENGTHS
    z = np.arange(0, zmax + dz / 2, dz)
    cz = np.full(z.shape,
                 float(chl)) if chl_profile is None else np.asarray(chl_profile, float)
    aph = bricaud_astar(cz, wl) * cz[:, None]                 # (z, l)
    frac = (np.arange(nt) + 0.5) / nt
    dt = DL / nt
    hours = 12 - DL / 2 + frac * DL
    Ed0 = np.pi / 2 * PAR / DL * np.sin(np.pi * frac)                 # mol m-2 h-1
    cosw = refracted_mu(solar_cosine(lat, yd, frac))
    S = par_spectrum(wl)
    pp = np.zeros(z.size)
    for k in range(nt):
        Kd = case1.kd(cz, cosw[k], wl, sst)                    # (z, l)
        tau = np.concatenate([np.zeros((1, wl.size)),
                              np.cumsum(0.5 * (Kd[1:] + Kd[:-1]) * dz, axis=0)])
        # (z, l) mol m-2 h-1 nm-1
        E = Ed0[k] * S * np.exp(-tau)
        epar = np.trapezoid(E, wl, axis=1) / 3600e-6                   # umol m-2 s-1
        ea = np.trapezoid(aph * E, wl, axis=1)                         # mol m-3 h-1
        if ek == "table":
            Ek = ek_table(z, hours[k])
        elif ek == "chl":
            Ek = np.full(z.size, ek_chl(chl))
        else:
            Ek = np.full(z.size, float(ek))
        x = np.maximum(epar, 1e-12) / Ek
        phi = phi_max * np.tanh(x) / x
        pp += 12000.0 * phi * ea * dt                                  # mg C m-3 d-1
    NPP = float(np.trapezoid(pp, z))
    if not full_output:
        return NPP
    return dict(NPP=NPP, z=z, pp_z=pp, chl_z=cz, DL=DL)
