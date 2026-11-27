"""Copernicus-GlobColour (CMEMS) primary production, as documented.

The CMEMS ocean-colour primary production (PP) product
(OCEANCOLOUR_GLO_BGC_L4_NRT_009_102, OCEANCOLOUR_GLO_BGC_L4_MY_009_104 and the
Atlantic 009_116 / 009_118) is "based on the Antoine and Morel algorithm" (Antoine &
Morel 1996), with a Chl profile reconstructed following Uitz et al. (2006). Its inputs
are merged Copernicus-GlobColour Chl, PAR and Kd(PAR), OSTIA SST and the GLORYS12V1
mixed-layer depth (CMEMS QUID CMEMS-OC-QUID-009-101to104-111-113-116-118 and SQO;
Remote Sens. 16, 4588, 2024). The product is monthly, at 4 km globally and 1 km over
the Atlantic, in mg C m-2 d-1.

The documents give no equations, so this module is a reconstruction from the two cited
papers, using modules already in the package:

    PP      = Morel (1991) spectral model, as adapted by Antoine & Morel (1996)
              (`satpp.models.morel91`):
              P = 12 Chl(z) a*max phi_mu_max KPUR(T) f(x)
    Chl(z)  = Uitz et al. (2006) profile, the sum of the micro-, nano- and pico-
              phytoplankton profiles of `satpp.chlorophyll.uitz2006`: shaped on
              z / Zeu in stratified water, uniform where Zeu < MLD

Differences from the operational processor, which is not public:
  * Kd(l) follows Lee et al. (2005) from Case-1 IOPs, as in `morel91`, not the Case-1
    optics of Morel (1997) that the SQO also cites; satellite Kd(PAR) is not used.
  * The Uitz profile is the sum of the class profiles rather than the total-Chl
    profile of Uitz et al. (2006).
  * Surface light is a clear-sky spectrum scaled to the daily PAR, spread as a half
    sine over the day; Antoine & Morel (1996) used a Tanre et al. (1979) atmosphere.
  * Where the Uitz profile reaches zero, Chl is held at 1e-4 mg m-3 so that the
    Case-1 optics stay finite.
  * Integration runs to the depth of 0.1 % noon PAR (about 1.5 Zeu, the "productive
    layer" of Antoine & Morel 1996).

References
----------
Antoine, D. & Morel, A. (1996). Oceanic primary production: 1. Adaptation of a
spectral light-photosynthesis model in view of application to satellite chlorophyll
observations. Global Biogeochem. Cycles 10, 43-55.
Uitz, J., Claustre, H., Morel, A. & Hooker, S. B. (2006). Vertical distribution of
phytoplankton communities in open ocean: an assessment based on surface chlorophyll.
J. Geophys. Res. 111, C08005.
Copernicus Marine Service (2024). Quality Information Document for the ocean colour
products 009_101-104, 111, 113, 116 and 118 (CMEMS-OC-QUID); Overview of operational
global and regional ocean colour essential ocean variables within the Copernicus
Marine Service, Remote Sens. 16, 4588 (2024).

Units: PAR mol photons m-2 d-1, Chl mg m-3, SST degrees C, MLD m. Returns mg C m-2 d-1.
"""
import numpy as np

from ..chlorophyll.uitz2006 import class_profiles
from . import morel91 as _morel91

CHL_FLOOR = 1e-4    # mg m-3; keeps the Case-1 optics finite where the profile is zero


def chl_profile(chl, mld, z):
    """Total Chl profile of Uitz et al. (2006).

    Parameters
    ----------
    chl : float
        Surface Chl [mg m-3].
    mld : float
        Mixed-layer depth [m].
    z : ndarray
        Depths [m].

    Returns
    -------
    profile : ndarray
        Chl [mg m-3] at `z`, the sum of the three size classes.
    regime : {'stratified', 'mixed'}
        Water type.
    zeu : float
        Euphotic depth of the profile [m].
    """
    prof, regime, zeu = class_profiles(chl, mld, np.asarray(z, float))
    return sum(prof.values()), regime, zeu


def globcolour(PAR, chl, lat, yd, sst, mld, full_output=False, **kwargs):
    """Daily NPP of the CMEMS / GlobColour primary production algorithm.

    The Morel (1991) / Antoine & Morel (1996) spectral model run through the
    Uitz et al. (2006) Chl profile.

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
    sst : float
        Sea surface temperature [degrees C].
    mld : float
        Mixed-layer depth [m].
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.
    **kwargs
        Passed to `satpp.models.morel91.morel91` (e.g. ``phi_mu_max``,
        ``kpur20``, ``dz``).

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, the dict of `morel91` with
        ``regime`` and ``zeu`` added.
    """
    regime, zeu = chl_profile(chl, mld, np.zeros(1))[1:]
    o = _morel91.morel91(PAR, chl, lat, yd, sst,
                         chl_profile=lambda z: np.maximum(chl_profile(chl, mld, z)[0],
                                                          CHL_FLOOR),
                         full_output=True, **kwargs)
    if not full_output:
        return o["NPP"]
    return dict(o, regime=regime, zeu=zeu)
