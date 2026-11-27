"""Absorption-based production model of Barnes et al. (2014).

Barnes et al. (2014) found that production at Stn L4 in the Western English Channel
followed the light absorbed by phytoplankton at 665 nm more closely than Chl. Depth
profiles from 2009-2010 (0, 10, 25 and 50 m) gave (their Table 1, Eq. 7, and Eq. 7b)

    log10 PP(z) = 0.926 log10[E_PAR(z) a_ph(665, z)] - 1.984

with PP in mol C m-3 d-1, E_PAR in mol photons m-2 d-1 and a_ph in m-1, so that
E_PAR a_ph is the light absorbed by phytoplankton at 665 nm in mol photons m-3 d-1.
Column production is the integral of PP(z) from 0 to 50 m at 1 m steps. The slope
below 1 means production rises a little more slowly than absorbed light.

* **The printed column equation.** Eq. (7b) takes the log of the integral and puts the
  integral inside the regression, which mixes units. The module integrates the
  depth-resolved regression, as the text describes.
* **The light profile.** The paper does not say how E_PAR(z) was computed for the
  satellite application. The module uses E_PAR(z) = E_PAR(0) exp(-K_PAR z) with K_PAR
  as an input.
* **The a_ph profile.** a_ph(665) is either uniform ('cst' in Table 1) or scaled by
  seasonal Weibull curves fitted to CTD fluorescence at Stn L4 ('mod', their Fig. 7).
  The Weibull parameters are not given, so the seasonal shapes here are read from
  Fig. 7 at 0, 5, 10, 15, 20, 30, 40 and 50 m and should be taken as approximate.
* **Size classes.** Separate fits for micro- (> 10 µm) and nano+picophytoplankton
  (Table 1) are given as ``SIZE``. They are not used by default.

The model was calibrated at one coastal station and run with in situ a_ph. Elsewhere
it needs a_ph(665) from an IOP inversion or from Chl.

Barnes, M. K., Tilstone, G. H., Smyth, T. J., Widdicombe, C. E., Gloël, J.,
Robinson, C., Kaiser, J. & Suggett, D. J. (2014). Absorption-based algorithm of
primary production for total and size-fractionated phytoplankton in coastal waters.
Mar. Ecol. Prog. Ser. 504, 73-89.

Units: E_PAR mol photons m-2 d-1, a_ph m-1, K_PAR m-1. Returns mg C m-2 d-1.
"""
import numpy as np

from ..optics.phytoplankton import bricaud_astar

SLOPE, INTERCEPT = 0.926, -1.984
# Table 1: log10 PP(z) = a log10(E a_ph) + b for size classes (2009-2011)
SIZE = {"micro": (0.938, -2.012), "nanopico": (0.758, -1.902)}
ZMAX = 50.0
MOL_C = 12.011e3

# Seasonal a_ph(z) / a_ph(0), read from Fig. 7 (approximate)
PROFILE_Z = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0])
PROFILES = {
    "winter": np.array([1.0, 0.99, 0.98, 0.97, 0.96, 0.93, 0.92, 0.91]),
    "spring": np.array([1.0, 1.25, 1.45, 1.5, 1.5, 1.45, 1.35, 1.25]),
    "summer": np.array([1.0, 1.5, 2.0, 2.05, 1.7, 1.0, 0.75, 0.7]),
    "autumn": np.array([1.0, 1.3, 1.6, 1.5, 1.1, 0.85, 0.75, 0.72]),
}


def aph665_bricaud(chl):
    """a_ph(665) from Chl with Bricaud et al. (1998), for runs without IOPs.

    Parameters
    ----------
    chl : float or array_like
        Chl [mg m-3].

    Returns
    -------
    ndarray
        a_ph(665) [m-1].
    """
    chl = np.asarray(chl, float)
    return bricaud_astar(chl, [665.0])[..., 0] * chl


def relative_profile(z, season=None):
    """a_ph(665, z) / a_ph(665, 0).

    Parameters
    ----------
    z : array_like
        Depths [m].
    season : {None, 'winter', 'spring', 'summer', 'autumn'}, optional
        Uniform profile (None, default) or a seasonal shape from Fig. 7.

    Returns
    -------
    ndarray
        Relative a_ph at `z`.
    """
    z = np.asarray(z, float)
    if season is None:
        return np.ones_like(z)
    return np.interp(z, PROFILE_Z, PROFILES[season])


def pp_volumetric(absorbed, coef=(SLOPE, INTERCEPT)):
    """Daily production from light absorbed at 665 nm.

    Parameters
    ----------
    absorbed : float or array_like
        E_PAR a_ph(665) [mol photons m-3 d-1].
    coef : tuple, optional
        Slope and intercept of the log-log fit.

    Returns
    -------
    ndarray
        PP [mol C m-3 d-1], zero where nothing is absorbed.
    """
    a = np.asarray(absorbed, float)
    with np.errstate(divide="ignore"):
        return np.where(a > 0, 10.0 ** (coef[0] * np.log10(np.where(a > 0, a, 1.0))
                                         + coef[1]), 0.0)


def barnes14(PAR, aph665, kpar, season=None, zmax=ZMAX, dz=1.0, full_output=False):
    """Daily column NPP from a_ph(665).

    Parameters
    ----------
    PAR : float
        Daily surface PAR [mol photons m-2 d-1].
    aph665 : float
        Surface a_ph(665) [m-1].
    kpar : float
        PAR attenuation coefficient [m-1].
    season : {None, 'winter', 'spring', 'summer', 'autumn'}, optional
        Shape of the a_ph profile; None (default) keeps it uniform.
    zmax : float, optional
        Integration depth [m]. Default 50, as in the paper.
    dz : float, optional
        Depth step [m]. Default 1, as in the paper.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP``, ``z``,
        ``E`` [mol photons m-2 d-1], ``aph`` [m-1] and ``pp_z`` [mg C m-3 d-1].
    """
    z = np.arange(0.0, zmax + dz / 2, dz)
    E = PAR * np.exp(-kpar * z)
    aph = aph665 * relative_profile(z, season)
    pp_z = pp_volumetric(E * aph) * MOL_C
    npp = float(np.trapezoid(pp_z, z))
    if full_output:
        return dict(NPP=npp, z=z, E=E, aph=aph, pp_z=pp_z)
    return npp
