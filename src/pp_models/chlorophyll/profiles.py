
"""
Vertical Chl profiles.

shifted_gaussian   B(z) = B0 + h/(sigma sqrt(2 pi)) exp(-(z - zm)^2 / (2 sigma^2))
                   (Platt et al. 1988; Sathyendranath & Platt 1989)
sinusodal_profile  the same shape parameterised by rho and scaled so that B(0) equals the
                   surface Chl (PSM; the name is historical)
"""
import numpy as np

from .. import config


def shifted_gaussian(z, B0, zm, h, sigma):
    """Shifted-Gaussian Chl profile [mg m-3]: background B0 [mg m-3], peak depth zm [m],
    total peak biomass h [mg m-2] and width sigma [m]."""
    return B0 + h / (sigma * np.sqrt(2 * np.pi)) * np.exp(-(z - zm) ** 2 / (2 * sigma ** 2))


def sinusodal_profile(chl, sigma=24, rho=0.86, z_m=60, depths=None, mld=None):
    """Shifted-Gaussian Chl profile B(z) = B0 + h/(sigma*sqrt(2 pi)) exp(-(z-z_m)^2/(2 sigma^2)),
    scaled so that B(0) equals the surface (satellite) Chl.

    chl    : surface Chl [mg m-3] (scalar or array)
    sigma  : width of the peak [m]
    rho    : ratio of peak height to total biomass at z_m, H/(H+B0)
    z_m    : depth of the Chl maximum [m]
    (The name is kept for compatibility; the profile is Gaussian, not sinusoidal.)
    """
    depths = config.depths if depths is None else depths
    if mld is not None:
        depths = depths[depths<=mld]
    B_0 = chl / (1 + (rho / (1 - rho)) * np.exp(-z_m ** 2 / (2 * sigma ** 2)))
    h =  sigma * (rho / (1 - rho)) * B_0 * np.sqrt(2 * np.pi)
    gauss_height = h / (sigma * np.sqrt(2*np.pi))

    c_arr = -0.5 * ( (depths - z_m) / sigma ) ** 2
    # Only the Gaussian term is set to zero where it would underflow; the background B_0
    # remains (previously the whole profile was zeroed, giving log10(0) in the PSM light profile).
    gauss = np.where(np.abs(c_arr) > 675., 0.0, np.exp(np.maximum(c_arr, -675.)))
    if np.iterable(chl):
        chl_profile = gauss_height[...,None] * gauss + B_0[...,None]
    else:
        chl_profile = gauss_height * gauss + B_0
    return chl_profile
