"""PAR-based depth- and time-resolved model of Asanuma et al. (2000).

Asanuma, Tanaka, Matsumoto & Kawano (2000) built an empirical model from cruises in
the Kuroshio and the western equatorial Pacific and from the Behrenfeld & Falkowski
(1997) productivity database. It is the NASDA/JAXA model run on OCTS and SeaWiFS:

    PP      = ∫∫ P^B(z, T, PAR(0)) C(z) PAR(0, t) / PAR(0, noon) dz dt     (Eq. 1)
    PAR%(z)  = 10^[(-0.025 C0 - 0.017) z + 2]                               (Eq. 3)
    C(z)     = [0.1 - 0.7 C0 exp(-0.8 PAR%)] exp(-0.8 PAR%) + C0           (Eq. 4)
    P^B      = 20 [1 - exp(-0.01 a PAR%)] exp(-0.01 b PAR%)                 (Eq. 2)
    a        = 0.1 s PAR(0) + i
    s        = -0.0002 T^3 + 0.0072 T^2 - 0.0331 T + 0.3
    i        =  0.0004 T^3 - 0.0196 T^2 + 0.2134 T - 0.6158
    b        =  0.00113 T^3 - 0.0486 T^2 + 0.4811 T + 1.8818

with PAR% the percentage of surface PAR, C0 surface Chl [mg m-3], T the SST [°C],
PAR(0) the daily surface PAR [Ein m-2 d-1] and P^B in mg C (mg Chl)-1 h-1. The
coefficients a (light limitation) and b (photoinhibition) were fitted to the
Behrenfeld & Falkowski data between 5 and 27 °C. The light-limited slope therefore
grows with the daily surface PAR, so P^B at a given PAR% is higher on brighter days.

The time integral follows Asanuma et al. (2003): P^B is evaluated at the noon light
field and scaled through the day by the surface PAR relative to noon. With a sine day
that factor integrates to 2 DL / π hours.

Eq. (4) is printed as [1 - {0.9 + 0.7 C0 exp(-0.8 PAR%)}] exp(-0.8 PAR%) + C0 in the
2000 paper and as [0.1 - a C0 exp(-b PAR%)] exp(-b PAR%) + C0 (a = 0.7, b = 0.8) in
2003; the two are the same. With PAR% in percent the correction only matters below
about 5 % light, and C(z) tends to 0.1 + 0.3 C0 at depth: a deep maximum in
oligotrophic water and a deep decrease where C0 > 0.14 mg m-3.

Choices this module makes where the papers do not give the detail:
  * The column is integrated to the 0.1 % light depth of Eq. (3).
  * Where a < 0 (low PAR at low or high temperature) P^B is set to zero.
  * Asanuma et al. (2003) added a Case-2 version with K_d(490). Its regression of
    K_d on Chl (their Eq. 7, -exp(0.052 C0 - 0.06) + 1.1) gives K_d = 0.16 m-1 at
    low Chl and negative values above 9 mg m-3, and the sign of the correction in
    Eq. 10 would make turbid water clearer; it is not implemented.

Asanuma, I., Tanaka, T., Matsumoto, K. & Kawano, T. (2000). Primary productivity model
based on photosynthetically available radiation. Proc. SPIE 4154, 153-158.
Asanuma, I., Nieke, J., Sasaoka, K., Matsumoto, K. & Kawano, T. (2003). Optical
properties control primary productivity model on the East China Sea. Proc. SPIE 4892,
312-319.

Units: PAR mol photons m-2 d-1, Chl mg m-3, SST °C. Returns mg C m-2 d-1.
"""
import numpy as np

from ..astronomy.solar import daylength_hours


def par_percent(chl, z):
    """Percentage of surface PAR at depth, Eq. (3).

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    z : array_like
        Depths [m].

    Returns
    -------
    ndarray
        PAR(z) / PAR(0) [%].
    """
    return 10.0 ** ((-0.025 * chl - 0.017) * np.asarray(z, float) + 2.0)


def chl_profile(chl, par_pct):
    """Chl profile from the light profile, Eq. (4).

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    par_pct : array_like
        PAR [% of surface].

    Returns
    -------
    ndarray
        C(z) [mg m-3].
    """
    e = np.exp(-0.8 * np.asarray(par_pct, float))
    return (0.1 - 0.7 * chl * e) * e + chl


def coefficients(sst, par0):
    """Light-limitation and inhibition coefficients, Eqs. (2-1) to (2-2).

    Parameters
    ----------
    sst : float
        Temperature [°C].
    par0 : float
        Daily surface PAR [mol photons m-2 d-1].

    Returns
    -------
    a, b : float
        Coefficients of Eq. (2).
    """
    T = float(sst)
    s = -0.0002 * T**3 + 0.0072 * T**2 - 0.0331 * T + 0.3
    i = 0.0004 * T**3 - 0.0196 * T**2 + 0.2134 * T - 0.6158
    b = 0.00113 * T**3 - 0.0486 * T**2 + 0.4811 * T + 1.8818
    return 0.1 * s * par0 + i, b


def pb(par_pct, sst, par0):
    """Chl-specific carbon fixation rate at noon, Eq. (2).

    Parameters
    ----------
    par_pct : array_like
        PAR [% of surface].
    sst : float
        Temperature [°C].
    par0 : float
        Daily surface PAR [mol photons m-2 d-1].

    Returns
    -------
    ndarray
        P^B [mg C (mg Chl)-1 h-1], zero where a < 0.
    """
    a, b = coefficients(sst, par0)
    if a <= 0:
        return np.zeros_like(np.asarray(par_pct, float))
    p = np.asarray(par_pct, float)
    return 20.0 * (1 - np.exp(-0.01 * a * p)) * np.exp(-0.01 * b * p)


def asanuma(PAR, chl, sst, lat, yd, light_floor=0.1, dz=0.5, full_output=False):
    """Daily column NPP.

    Parameters
    ----------
    PAR : float
        Daily PAR [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    sst : float
        Temperature [°C].
    lat : float
        Latitude [degrees].
    yd : float
        Day of year.
    light_floor : float, optional
        Integration down to this percentage of surface PAR. Default 0.1.
    dz : float, optional
        Depth step [m].
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP``, ``z``,
        ``par_pct``, ``chl_z``, ``pb`` [mg C (mg Chl)-1 h-1], ``pp_z``
        [mg C m-3 d-1], ``hours`` (the effective light hours) and ``zmax``.
    """
    DL = float(daylength_hours(lat, yd))
    if not (PAR > 0 and chl > 0 and DL > 0):
        return dict(NPP=0.0) if full_output else 0.0
    zmax = (2.0 - np.log10(light_floor)) / (0.025 * chl + 0.017)
    z = np.append(np.arange(0.0, zmax, dz), zmax)
    pct = par_percent(chl, z)
    c = chl_profile(chl, pct)
    p = pb(pct, sst, PAR)
    hours = 2 * DL / np.pi
    pp_z = p * c * hours
    npp = float(np.trapezoid(pp_z, z))
    if full_output:
        return dict(NPP=npp, z=z, par_pct=pct, chl_z=c, pb=p, pp_z=pp_z, hours=hours,
                    zmax=zmax)
    return npp
