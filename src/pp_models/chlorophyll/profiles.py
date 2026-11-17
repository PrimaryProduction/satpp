
"""Vertical Chl profiles.

Functions
---------
shifted_gaussian
    ``B(z) = B0 + h / (sigma sqrt(2 pi)) exp(-(z - zm)^2 / (2 sigma^2))``
    (Platt et al. 1988; Sathyendranath & Platt 1989).
sinusodal_profile
    The same shape parameterised by rho and scaled so that B(0) equals the surface
    Chl (PSM; the name is historical).
"""
import numpy as np

from .. import config


def shifted_gaussian(z, B0, zm, h, sigma):
    """Shifted-Gaussian Chl profile.

    Parameters
    ----------
    z : float or array_like
        Depth [m].
    B0 : float
        Background Chl [mg m-3].
    zm : float
        Depth of the Chl maximum [m].
    h : float
        Chl in the peak above the background [mg m-2].
    sigma : float
        Width of the peak [m].

    Returns
    -------
    float or ndarray
        Chl [mg m-3].
    """
    return (B0 + h / (sigma * np.sqrt(2 * np.pi))
            * np.exp(-(z - zm) ** 2 / (2 * sigma ** 2)))


def sinusodal_profile(chl, sigma=24, rho=0.86, z_m=60, depths=None, mld=None):
    """Shifted-Gaussian Chl profile scaled to the surface Chl.

    The name is kept for compatibility; the profile is Gaussian.

    Parameters
    ----------
    chl : float or ndarray
        Surface (satellite) Chl [mg m-3].
    sigma : float, optional
        Width of the peak [m]. Default 24.
    rho : float, optional
        Ratio of the peak height to the total biomass at `z_m`, ``H / (H + B0)``.
        Default 0.86.
    z_m : float, optional
        Depth of the Chl maximum [m]. Default 60.
    depths : ndarray, optional
        Depths [m]. Default ``config.depths``.
    mld : float, optional
        Only return depths down to the mixed-layer depth [m].

    Returns
    -------
    ndarray
        Chl [mg m-3] at `depths`, shape ``chl.shape + depths.shape``.
    """
    depths = config.depths if depths is None else depths
    if mld is not None:
        depths = depths[depths<=mld]
    B_0 = chl / (1 + (rho / (1 - rho)) * np.exp(-z_m ** 2 / (2 * sigma ** 2)))
    h =  sigma * (rho / (1 - rho)) * B_0 * np.sqrt(2 * np.pi)
    gauss_height = h / (sigma * np.sqrt(2*np.pi))

    c_arr = -0.5 * ( (depths - z_m) / sigma ) ** 2
    # Only the Gaussian term is set to zero where it would underflow; the background B_0
    # remains (previously the whole profile was zeroed, giving log10(0) in the PSM light
    # profile).
    gauss = np.where(np.abs(c_arr) > 675., 0.0, np.exp(np.maximum(c_arr, -675.)))
    if np.iterable(chl):
        chl_profile = gauss_height[...,None] * gauss + B_0[...,None]
    else:
        chl_profile = gauss_height * gauss + B_0
    return chl_profile
