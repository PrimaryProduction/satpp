"""PSM primary production model (Platt & Sathyendranath; Kulk et al. 2020).

PSM primary production (Platt & Sathyendranath; Kulk et al. 2020) built on the modules
in this repository.

    P(z,t) = B(z) P^B_m [1 - exp(-I*(z,t))],
    I*     = sum_l alpha^B a*(z,l)/abar*(z) E0(z,t,l) dl / P^B_m,     E0 = Ed / mu_d

alpha^B units are selected with `alpha_units`:
    "W"    : mg C mg Chl-1 h-1 (W m-2)-1   (legacy PSM Fortran; factor 6022/(2.77*36))
    "umol" : mg C mg Chl-1 h-1 (umol m-2 s-1)-1   (Kulk et al. 2020; factor 1e6/3600)
Irradiance from pp_models.light.surface is in Einst m-2 h-1 nm-1, production in mg C m-3
h-1.

(This file replaces an earlier, unfinished port that referenced undefined names.)
"""
import numpy as np

from .. import config
from ..astronomy import daylight
from ..light import surface, underwater
from ..optics import water
from ..optics.phytoplankton import calc_ac

# per (W m-2)        -> per (Einst m-2 h-1)
ALPHA_FACTOR = {"W": 6022.0 / (2.77 * 36.0),
                # per (umol m-2 s-1) -> per (Einst m-2 h-1)
                "umol": 1e6 / 3600.0}


def instant(chl_profile, dtm, lat, par, alpha_b, pbm, alpha_units="W",
            yellow_substance=None, wavelengths=None, depths=None, cloud=0):
    """PSM production profile at one time.

    Uses the true solar zenith for that time and the PSM bio-optics.

    Parameters
    ----------
    chl_profile : ndarray
        Chl [mg m-3] at `depths`.
    dtm : datetime-like
        Date and local solar time.
    lat : float
        Latitude [degrees north].
    par : float
        Daily PAR [Einst m-2 d-1].
    alpha_b : float
        Initial slope alpha^B, per W m-2 or per umol m-2 s-1 (see `alpha_units`).
    pbm : float
        Assimilation number P^B_m [mg C (mg Chl)-1 h-1].
    alpha_units : {'W', 'umol'}, optional
        Units of `alpha_b`. Default 'W' (legacy PSM code).
    yellow_substance : float, optional
        CDOM at 440 nm as a fraction of aph(440). Default ``config.yellow_substance``.
    wavelengths : ndarray, optional
        Wavelengths [nm]. Default ``config.wavelengths``.
    depths : ndarray, optional
        Depths [m]. Default ``config.depths``.
    cloud : float, optional
        Cloud cover [%]. Default 0.

    Returns
    -------
    dict
        ``pp`` production [mg C m-3 h-1] at `depths`, the underwater (``irz``) and
        surface (``irs``) light fields and ``zenith_deg``.
    """
    wavelengths = config.wavelengths if wavelengths is None else wavelengths
    depths = config.depths if depths is None else depths
    d_lambda = water.all(wavelengths=wavelengths)["d_lambda"]
    irs = surface.instant(dtm, lat, par, wavelengths=wavelengths, cloud=cloud)
    if irs["i_zero"] <= 0:
        return dict(pp=np.zeros(len(depths)), irz=None, irs=irs)
    zenith_deg = np.rad2deg(daylight.zenith(dtm, lat))
    irz = underwater.compute_profile(chl_profile, zenith_deg, irs["direct"],
                                     irs["diffuse"],
                                        yellow_substance=yellow_substance,
                                        wavelengths=wavelengths, depths=depths)
    ac, _ = calc_ac(chl_profile, wavelengths=wavelengths)
    alpha = alpha_b * ALPHA_FACTOR[alpha_units] * ac / ac.mean(axis=1)[:, None]
    i_alpha = np.sum(d_lambda * alpha * irz["Iz"] / irz["mu_d"], axis=1)
    pp = chl_profile * pbm * (1 - np.exp(-i_alpha / pbm))
    return dict(pp=pp, irz=irz, irs=irs, zenith_deg=zenith_deg)


def daily(chl_profile, dtm, lat, par, alpha_b, pbm, steps=12, **kw):
    """Daily PSM production.

    Midpoint rule over `steps` equal intervals between sunrise and sunset.

    Parameters
    ----------
    chl_profile : ndarray
        Chl [mg m-3] at the depths.
    dtm : datetime-like
        Date.
    lat : float
        Latitude [degrees north].
    par : float
        Daily PAR [Einst m-2 d-1].
    alpha_b : float
        Initial slope alpha^B (see `instant`).
    pbm : float
        Assimilation number P^B_m [mg C (mg Chl)-1 h-1].
    steps : int, optional
        Number of time steps. Default 12.
    **kw
        Passed to `instant`.

    Returns
    -------
    dict
        ``pp_z`` profile [mg C m-3 d-1], ``pp`` column total [mg C m-2 d-1],
        ``pp_tz`` the hourly field, ``times`` and the step ``dt_h`` [h].
    """
    depths = config.depths if kw.get("depths") is None else kw["depths"]
    times, dt_h = daylight.time_midpoints(dtm, lat, steps)
    pp_tz = np.array([instant(chl_profile, t, lat, par, alpha_b, pbm,
                              **kw)["pp"] for t in times])
    pp_z = pp_tz.sum(axis=0) * dt_h
    return dict(pp_z=pp_z, pp=np.trapezoid(pp_z, depths), pp_tz=pp_tz, times=times,
                dt_h=dt_h)
