"""DRPP depth-resolved primary productivity model (Sundararaman & Shanmugam 2023).

DRPP: depth-resolved primary productivity model of Sundararaman & Shanmugam (2023, IEEE
Access 11, 21144-21159, doi:10.1109/ACCESS.2023.3249235). VGPM-style, with an empirical
vertical shape:

    PP(z)   = Chl(z) P^B_z DL,   P^B_z = P^B_rel(z) P^B_opt                   (Eqs. 2-3)
    P^B_rel = (104.6 PAR_rel - 4.003) / (11.89 + PAR_rel)    [%],  PAR_rel in %  (Eq. 7)
          or  82.39 exp(-((zeta - 0.5998) / 2.1460)^2)       [%],  zeta = Kpar z (Eq. 9)
    P^B_opt : M1 = VGPM polynomial (Eq. 5), or the paper's regressions M2-M8 (Table 3);
              M8 ("SSTCP", best in the paper) = (0.1497 SST - 3.3061) + (0.0178 SPAR -
              4.2006) + 10^(-0.0091 SCHL + 0.9598)
    DIPP    : VGPM (Eq. 4) with P^B_opt from M1 or M8 (see satpp.models.vgpm)

Both P^B_rel curves were fitted to medians of 712 OSU/BCO-DMO 14C profiles; they are
percentages of P^B_opt, which is the maximum over the profile (not the surface value),
so P^B_rel stays below 100 % (Eq. 7 reaches 93 % at the surface, Eq. 9 peaks at 82 % at
zeta = 0.6).

Inputs this module has to supply (the paper uses measured profiles):
  * Kpar: from Kd(490) with Morel et al. (2007) (kdpar_morel2007); Kd(490) from Chl with
    Morel & Maritorena (2001) (kd490_morel_maritorena2001) unless given.
  * Chl(z): uniform by default, or an array on the depth grid.
  * Integration to the 1 % light depth (zeta = 4.6). DL from the OSU day length.
Units: PAR mol photons m-2 d-1 (SPAR), Chl mg m-3, SST C. Returns mg C m-2 d-1.
"""
import numpy as np

from ..astronomy.solar import daylength_hours
from ..optics.attenuation import kd490_morel_maritorena2001, kdpar_morel2007
from .vgpm import pbopt as vgpm_pbopt


def pbopt(sst, chl, par, model="M8"):
    """Optimal Chl-specific rate of the DRPP (Table 3, M2-M8) or the VGPM (M1).

    Parameters
    ----------
    sst : float
        Temperature [degrees C].
    chl : float
        Chl [mg m-3].
    par : float
        Daily PAR [mol photons m-2 d-1].
    model : {'M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8'}, optional
        Regression. Default 'M8'.

    Returns
    -------
    float
        P^B_opt [mg C (mg Chl)-1 h-1].
    """
    T, C, E = float(sst), float(chl), float(par)
    forms = {
        "M1": lambda: float(vgpm_pbopt(T)),
        "M2": lambda: 0.1688 * T + 1.7340,
        "M3": lambda: 10 ** (-0.2508 * C + 0.8269),
        "M4": lambda: 0.1106 * E + 0.8395,
        "M5": lambda: 10 ** (-0.3044 * C + 0.7088) + 10 ** (0.0210 * E - 0.6250),
        "M6": lambda: (0.1570 * T - 4.0713) + 10 ** (-0.0214 * C + 0.7945),
        "M7": lambda: (0.1560 * T + 1.0966) + (0.0197 * E + 0.2021),
        "M8": lambda: ((0.1497 * T - 3.3061) + (0.0178 * E - 4.2006)
                       + 10 ** (-0.0091 * C + 0.9598)),
    }
    return forms[model]()


def pbrel_par(par_rel_pct):
    """Relative P^B as a function of relative PAR.

    Parameters
    ----------
    par_rel_pct : float or array_like
        PAR as a percentage of the surface value.

    Returns
    -------
    float or ndarray
        P^B / P^B_opt.
    """
    x = np.asarray(par_rel_pct, float)
    return np.clip((104.6 * x - 4.003) / (11.89 + x), 0, None) / 100.0


def pbrel_zeta(zeta):
    """Relative P^B as a function of optical depth.

    Parameters
    ----------
    zeta : float or array_like
        Optical depth, K_PAR z.

    Returns
    -------
    float or ndarray
        P^B / P^B_opt.
    """
    return 82.39 * np.exp(-((np.asarray(zeta, float) - 0.5998) / 2.1460) ** 2) / 100.0


def drpp(PAR, chl, sst, lat, yd, pbopt_model="M8", shape="zeta", kd490=None,
         chl_profile=None, dz=0.25, full_output=False):
    """Daily NPP of the depth-resolved production model (DRPP).

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    sst : float
        Sea surface temperature [degrees C].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    pbopt_model : str, optional
        Regression for P^B_opt (see `pbopt`). Default 'M8'.
    shape : {'zeta', 'par'}, optional
        Vertical shape of P^B, as a function of optical depth (default) or of relative
        PAR.
    kd490 : float, optional
        Kd(490) [m-1]. Default: from Chl (Morel & Maritorena 2001).
    chl_profile : ndarray, optional
        Chl [mg m-3] on the model depth grid. Default uniform surface Chl.
    dz : float, optional
        Depth step [m]. Default 0.25.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP`` and
        ``z``, ``pp_z``, ``pbrel``, ``pbopt``, ``kpar``, ``zeu`` and ``DL``.
    """
    DL = daylength_hours(lat, yd)
    if PAR <= 0 or DL <= 0:
        return dict(NPP=0.0) if full_output else 0.0
    kd490 = float(kd490_morel_maritorena2001(chl)) if kd490 is None else kd490
    kpar = float(kdpar_morel2007(kd490))
    zeu = np.log(100) / kpar
    z = np.arange(0, zeu + dz / 2, dz)
    z[-1] = min(z[-1], zeu)
    cz = np.full(z.shape,
                 float(chl)) if chl_profile is None else np.asarray(chl_profile, float)
    pb = pbopt(sst, chl, PAR, pbopt_model)
    if shape == "zeta":
        rel = pbrel_zeta(kpar * z)
    else:
        rel = pbrel_par(100 * np.exp(-kpar * z))
    pp_z = cz * pb * rel * DL                                   # mg C m-3 d-1
    NPP = float(np.trapezoid(pp_z, z))
    if not full_output:
        return NPP
    return dict(NPP=NPP, z=z, pp_z=pp_z, pbopt=pb, pbrel=rel, kpar=kpar, zeu=zeu, DL=DL)
