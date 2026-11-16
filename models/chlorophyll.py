
import numpy as np

from . import config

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
    # remains (previously the whole profile was zeroed, giving log10(0) in light_profile).
    gauss = np.where(np.abs(c_arr) > 675., 0.0, np.exp(np.maximum(c_arr, -675.)))
    if np.iterable(chl):
        chl_profile = gauss_height[...,None] * gauss + B_0[...,None]
    else:
        chl_profile = gauss_height * gauss + B_0
    return chl_profile
