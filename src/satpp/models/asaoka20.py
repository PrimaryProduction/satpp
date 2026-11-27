"""Asaoka et al. (2020) GOCI primary production model for Hiroshima Bay.

Modified Kameda & Ishizaka model for Hiroshima Bay with hourly GOCI data:
Asaoka, Nakada, Umehara, Ishizaka & Nishijima (2020), "Estimation of spatial
distribution of coastal ocean primary production in Hiroshima Bay, Japan, with a
geostationary ocean color satellite", Estuar. Coast. Shelf Sci. 244, 106897,
doi:10.1016/j.ecss.2020.106897.
(The catalogue lists this as "Takano et al. 2020, ECSS 235, 106571"; no such paper turns
up.
The Hiroshima Bay GOCI model with these features is Asaoka et al.)

The original Kameda & Ishizaka (2005) VGPM (kameda05.py, Eqs. 4 and 6 of Asaoka et al.)
gave r2 = 0.109 against 14C in the bay. Three changes produce Eq. 9:

    IPP     = 0.1362 * Pobs * [E0 / (E0 + 4.1)] * Zeu * Chl_cor * Dirr    [mg C m-2 d-1]
    Pobs    = 0.0109 I + 0.388                                       [mg C mg Chl-1 h-1]
    Chl_cor = 3.46 * mean(hourly GOCI Chl)
    Dirr    = 12 h (fixed to match the field incubation protocol)
    Zeu     = depth of 1 % E0 from the GDPS extinction coefficient k_sat

  1. Pobs, a linear fit to observed P^B against PAR (autumn data; the winter slope was
  0.0104),
     replaces P^B_opt(SST, Chl). Temperature and the small/large split are dropped.
  2. GOCI Chl was about a third of measured Chl (attributed to atmospheric correction in
     these waters), hence the factor 3.46.
  3. The VGPM coefficient 0.66125 becomes 0.1362, fitted to the bay's 14C data.
Result: r2 = 0.750, slope 1.00, RMSE 165 mg C m-2 d-1 (original: r2 0.109, slope 1.69,
RMSE 379).

The geostationary part is the Chl: the eight GOCI slots (09:00-16:00) are averaged to
one daily Chl, which fills cloud and tidal-turbidity gaps that a single polar-orbiter
pass leaves.
E0 and SST come from MODIS-Aqua.

Choices where the manuscript is unclear:
  * I. The paper gives I as PAR in "E m-2 s-1" (the accepted manuscript loses the micro
    sign elsewhere too, e.g. Chl in "g L-1"). It is taken here as the mean daytime PAR
    in umol photons m-2 s-1, I = E0 * 1e6 / (Dirr * 3600); this reproduces the reported
    PP range.
    Pass `I` to override.
  * Zeu. Eq. 5 is printed as "E%(z) = 1 = exp{2.3 (k_sat) z}". Zeu = ln(100) / k_sat is
    used, treating k_sat as a natural-log attenuation coefficient. The GDPS product
    behind k_sat is not named; Kd(490) or Kd(PAR) are the candidates.
Units: E0 mol photons m-2 d-1, Chl mg m-3, k_sat m-1.
"""
import numpy as np

from . import kameda05

COEF, CHL_FACTOR, DIRR = 0.1362, 3.46, 12.0
P_SLOPE, P_INTERCEPT = 0.0109, 0.388


def daily_chl(chl_hourly):
    """Mean of the valid hourly GOCI Chl retrievals.

    Parameters
    ----------
    chl_hourly : float or array_like
        Chl per slot [mg m-3]; NaN for missing slots.

    Returns
    -------
    float
        Daily mean Chl [mg m-3].
    """
    c = np.asarray(chl_hourly, float)
    return float(np.nanmean(c)) if c.ndim else float(c)


def pobs(I):  # noqa: E741 (symbol from the paper)
    """Observed Chl-specific production from light, ``0.0109 I + 0.388``.

    Parameters
    ----------
    I : float or array_like
        Mean daytime PAR [umol photons m-2 s-1].

    Returns
    -------
    float or ndarray
        P^B [mg C (mg Chl)-1 h-1].
    """
    return P_SLOPE * np.asarray(I, float) + P_INTERCEPT


def asaoka20(PAR, chl_hourly, k_sat, sst=None, I=None, variant="asaoka", coef=COEF,  # noqa: E741
             chl_factor=CHL_FACTOR, dirr=DIRR, full_output=False):
    """Daily NPP of the Hiroshima Bay model of Asaoka et al. (2020).

    Parameters
    ----------
    PAR : float
        Daily PAR [mol photons m-2 d-1].
    chl_hourly : float or array_like
        GOCI Chl per hourly slot [mg m-3]; averaged to a daily value.
    k_sat : float
        Attenuation coefficient [m-1]; Zeu = ln(100) / k_sat.
    sst : float, optional
        Temperature [degrees C]; needed for ``variant='original'``.
    I : float, optional
        Mean daytime PAR [umol photons m-2 s-1]. Default: from `PAR` over `dirr`.
    variant : {'asaoka', 'original'}, optional
        Eq. 9 of the paper (default), or Kameda & Ishizaka (2005) with the same Chl
        averaging, Zeu and day length.
    coef : float, optional
        Scaling coefficient. Default 0.1362.
    chl_factor : float, optional
        Correction of GOCI Chl. Default 3.46.
    dirr : float, optional
        Day length [h]. Default 12.
    full_output : bool, optional
        Return a dict of intermediate fields instead of NPP.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP``, ``pb``,
        ``chl_daily``, ``chl_used``, ``zeu``, ``I`` and ``light_factor``.
    """
    chl = daily_chl(chl_hourly)
    zeu = np.log(100.0) / k_sat
    light = PAR / (PAR + 4.1)
    if variant == "asaoka":
        I = PAR * 1e6 / (dirr * 3600.0) if I is None else I  # noqa: E741
        pb = float(pobs(I))
        chl_used = chl_factor * chl
        npp = coef * pb * light * zeu * chl_used * dirr
    elif variant == "original":
        if sst is None:
            raise ValueError("variant='original' needs sst")
        pb = float(kameda05.pbopt(sst, chl))
        chl_used = chl
        npp = 0.66125 * pb * light * zeu * chl_used * dirr
    else:
        raise ValueError(variant)
    if not full_output:
        return float(npp)
    return dict(NPP=float(npp), pb=pb, chl_daily=chl, chl_used=chl_used, zeu=float(zeu),
                I=I if variant == "asaoka" else None, light_factor=light)
