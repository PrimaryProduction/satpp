"""Case-1 water: inherent optical properties derived from Chl alone.

Functions
---------
iops
    Spectral absorption and backscatter from Chl.
giop_inputs
    aph(443), adg(443), bbp(443) and the bbp slope that GIOP-type models expect.
kd
    Spectral Kd from `iops` with Lee et al. (2005).
"""
import numpy as np

from .attenuation import kd_lee2005
from .phytoplankton import A_BRICAUD, E_BRICAUD, WAVELENGTHS_10NM, bricaud_astar
from .water import SALINITY, aw_10nm, betasw_ZHH2009

WAVELENGTHS = WAVELENGTHS_10NM


def iops(chl, wavelengths=WAVELENGTHS, yellow_substance=0.3, sst=20.0):
    """Case-1 inherent optical properties from Chl.

    Phytoplankton absorption follows Bricaud et al. (1998), CDOM and detritus are a
    fraction of aph(440) with slope 0.014 nm-1, particle backscatter follows Morel &
    Maritorena (2001), water absorption Pope & Fry (1997) and seawater scattering
    Zhang, Hu & He (2009).

    Parameters
    ----------
    chl : float or array_like
        Chl [mg m-3].
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 400-700 nm at 10 nm.
    yellow_substance : float, optional
        CDOM + detritus absorption at 440 nm as a fraction of aph(440). Default 0.3.
    sst : float, optional
        Temperature for seawater scattering [degrees C]. Default 20.

    Returns
    -------
    dict
        ``aw``, ``aph``, ``adg``, total ``a``, ``bbw``, ``bbp`` and total ``bb``
        [m-1].
    """
    wl = np.asarray(wavelengths, float)
    chl = np.asarray(chl, float)
    aph = chl[..., None] * bricaud_astar(chl, wl)
    aph440 = chl * np.interp(440, WAVELENGTHS_10NM, A_BRICAUD) * chl ** (
        np.interp(440, WAVELENGTHS_10NM, E_BRICAUD) - 1)
    adg = yellow_substance * aph440[..., None] * np.exp(-0.014 * (wl - 440))
    bbtilde = 0.002 + 0.01 * (0.5 - 0.25 * np.log10(np.maximum(chl, 1e-3)))
    bbp = 0.416 * chl[..., None] ** 0.766 * bbtilde[..., None] * (550 / wl)
    aw = aw_10nm(wl)
    bbw = betasw_ZHH2009(wl, SALINITY, sst) / 2
    return dict(aw=aw, aph=aph, adg=adg, a=aw + aph + adg, bbw=bbw, bbp=bbp,
                bb=bbw + bbp)


def giop_inputs(chl, yellow_substance=0.3):
    """GIOP-style inputs derived from Chl.

    aph(443) follows the CAFE/Bricaud normalisation and backscatter the PSM Case-1
    relations, so that the PSM and the IOP-based models see the same water.

    Parameters
    ----------
    chl : float
        Chl [mg m-3].
    yellow_substance : float, optional
        adg(440) as a fraction of aph(440). Default 0.3.

    Returns
    -------
    dict
        ``aph_443``, ``adg_443``, ``bbp_443`` [m-1] and the backscatter slope
        ``bbp_s``.
    """
    aph443 = 0.03711 * chl ** 0.61479
    adg443 = yellow_substance * aph443 * np.exp(-0.014 * 3)
    power = -np.log10(chl)
    bbtilda = np.clip((0.78 + 0.42 * power) * 0.01, 0.0005, 0.01)
    bbp443 = 0.407 * chl ** 0.795 * (660 / 443) ** power * bbtilda
    return dict(aph_443=aph443, adg_443=adg443, bbp_443=bbp443, bbp_s=max(power, 0.0))


def kd(chl, cosz_w, wavelengths=WAVELENGTHS, sst=20.0):
    """Spectral Kd of Case-1 water with Lee et al. (2005).

    Parameters
    ----------
    chl : float or array_like
        Chl [mg m-3].
    cosz_w : float
        Cosine of the in-water solar zenith angle.
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 400-700 nm at 10 nm.
    sst : float, optional
        Temperature for seawater scattering [degrees C]. Default 20.

    Returns
    -------
    ndarray
        Kd [m-1], shape ``chl.shape + (nl,)``.
    """
    iop = iops(chl, wavelengths, sst=sst)
    zen = np.rad2deg(np.arccos(np.clip(cosz_w, 1e-3, 1)))
    return kd_lee2005(iop["a"], iop["bb"], zen)
