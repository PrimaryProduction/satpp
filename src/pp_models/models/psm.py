"""
PSM primary production (Platt & Sathyendranath; Kulk et al. 2020) built on the modules
in this repository.

    P(z,t) = B(z) P^B_m [1 - exp(-I*(z,t))],
    I*     = sum_l alpha^B a*(z,l)/abar*(z) E0(z,t,l) dl / P^B_m,     E0 = Ed / mu_d

alpha^B units are selected with `alpha_units`:
    "W"    : mg C mg Chl-1 h-1 (W m-2)-1   (legacy PSM Fortran; factor 6022/(2.77*36))
    "umol" : mg C mg Chl-1 h-1 (umol m-2 s-1)-1   (Kulk et al. 2020; factor 1e6/3600)
Irradiance from pp_models.light.surface is in Einst m-2 h-1 nm-1, production in mg C m-3 h-1.

(This file replaces an earlier, unfinished port that referenced undefined names.)
"""
import numpy as np

from .. import config
from ..astronomy import daylight
from ..light import surface
from ..light import underwater
from ..optics import water
from ..optics.phytoplankton import calc_ac

ALPHA_FACTOR = {"W": 6022.0 / (2.77 * 36.0),   # per (W m-2)        -> per (Einst m-2 h-1)
                "umol": 1e6 / 3600.0}           # per (umol m-2 s-1) -> per (Einst m-2 h-1)


def instant(chl_profile, dtm, lat, par, alpha_b, pbm, alpha_units="W",
            yellow_substance=None, wavelengths=None, depths=None, cloud=0):
    """PP(z) [mg C m-3 h-1] at time dtm, with the true solar zenith for that time."""
    wavelengths = config.wavelengths if wavelengths is None else wavelengths
    depths = config.depths if depths is None else depths
    d_lambda = water.all(wavelengths=wavelengths)["d_lambda"]
    irs = surface.instant(dtm, lat, par, wavelengths=wavelengths, cloud=cloud)
    if irs["i_zero"] <= 0:
        return dict(pp=np.zeros(len(depths)), irz=None, irs=irs)
    zenith_deg = np.rad2deg(daylight.zenith(dtm, lat))
    irz = underwater.compute_profile(chl_profile, zenith_deg, irs["direct"], irs["diffuse"],
                                        yellow_substance=yellow_substance,
                                        wavelengths=wavelengths, depths=depths)
    ac, _ = calc_ac(chl_profile, wavelengths=wavelengths)
    alpha = alpha_b * ALPHA_FACTOR[alpha_units] * ac / ac.mean(axis=1)[:, None]
    i_alpha = np.sum(d_lambda * alpha * irz["Iz"] / irz["mu_d"], axis=1)
    pp = chl_profile * pbm * (1 - np.exp(-i_alpha / pbm))
    return dict(pp=pp, irz=irz, irs=irs, zenith_deg=zenith_deg)


def daily(chl_profile, dtm, lat, par, alpha_b, pbm, steps=12, **kw):
    """Daily PP: profile [mg C m-3 d-1], column total [mg C m-2 d-1], and the hourly field.

    Uses the midpoint rule over `steps` equal intervals between sunrise and sunset.
    """
    depths = config.depths if kw.get("depths") is None else kw["depths"]
    times, dt_h = daylight.time_midpoints(dtm, lat, steps)
    pp_tz = np.array([instant(chl_profile, t, lat, par, alpha_b, pbm, **kw)["pp"] for t in times])
    pp_z = pp_tz.sum(axis=0) * dt_h
    return dict(pp_z=pp_z, pp=np.trapezoid(pp_z, depths), pp_tz=pp_tz, times=times, dt_h=dt_h)
