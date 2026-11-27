"""Hirawake et al. (2011) absorption-based primary production model.

Absorption-based primary productivity model of Hirawake et al. (2011, Polar Biology 34,
291-302), in the form documented in the JAXA GCOM-C/SGLI ATBD (Hirawake, ver. 3.3),
which extends it to temperate waters. VGPM structure with Chl x P^B_opt replaced by a
function of phytoplankton absorption, so neither Chl nor SST is used:

    PP_eu   = 0.66125 [P_opt C_surf](ARA) E0/(E0 + 4.1) Zeu D_irr                (Eq. 1)
    ARA     = abar_ph(0-) E0 / D_irr           absorbed radiation per day length (Eq. 3)
    P_opt C = 10^(2.89497 + 1.39751 log10 ARA)   for 0 <= E0 < 20                (Eq. 4)
            = 10^(1.74729 + 0.96122 log10 ARA)   for 20 <= E0 < 40               (Eq. 5)
            = 10^(1.3221  + 0.79609 log10 ARA)   for E0 >= 40                    (Eq. 6)
    abar_ph(0-) = 0.59472 aph(443, 0-)^1.09856  (spectral mean over 400-700 nm)  (Eq. 7)

E0 daily PAR (mol photons m-2 d-1), D_irr day length (h), Zeu the 1 % light depth.

The 2011 Polar Biology coefficients (Southern Ocean) are not reproduced in the ATBD and
were not available here, so this module implements the ATBD (GCOM-C) version. The three
E0 ranges make P_opt C jump where E0 crosses 20 and 40 mol m-2 d-1.

Choices made here: Zeu from Kd(490) via Morel et al. (2007) K_PAR when not given (the
ATBD uses the SGLI euphotic-depth product). Units: returns mg C m-2 d-1.
"""
import numpy as np

from ..astronomy.solar import daylength_hours
from ..optics.attenuation import kdpar_morel2007


def abar_ph(aph443):
    """Spectrally averaged phytoplankton absorption from aph(443).

    Parameters
    ----------
    aph443 : float or array_like
        Phytoplankton absorption at 443 nm [m-1].

    Returns
    -------
    float or ndarray
        Mean absorption [m-1], ``0.59472 aph443^1.09856``.
    """
    return 0.59472 * np.asarray(aph443, float) ** 1.09856


def popt_c(ara, E0):
    """Optimal production from absorbed radiation (GCOM-C ATBD).

    Parameters
    ----------
    ara : float
        Absorbed radiation per hour of daylight.
    E0 : float
        Daily PAR [mol photons m-2 d-1], selects one of three regressions.

    Returns
    -------
    float
        P_opt x C_surf [mg C m-3 h-1].
    """
    la = np.log10(ara)
    if E0 < 20:
        return 10 ** (2.89497 + 1.39751 * la)
    if E0 < 40:
        return 10 ** (1.74729 + 0.96122 * la)
    return 10 ** (1.3221 + 0.79609 * la)


def hirawake(PAR, aph443, lat, yd, zeu=None, kd490=None, full_output=False):
    """Daily NPP of the absorption-based VGPM of Hirawake et al. (2011).

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    aph443 : float
        Phytoplankton absorption at 443 nm [m-1].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    zeu : float, optional
        Euphotic depth [m]. Default: from `kd490`.
    kd490 : float, optional
        Kd(490) [m-1], used when `zeu` is not given.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP`` and
        ``abar_ph``, ``ARA``, ``popt_c``, ``zeu`` and ``DL``.
    """
    DL = daylength_hours(lat, yd)
    if PAR <= 0 or DL <= 0:
        return dict(NPP=0.0) if full_output else 0.0
    if zeu is None:
        if kd490 is None:
            raise ValueError("give zeu or kd490")
        zeu = np.log(100) / float(kdpar_morel2007(kd490))
    ab = float(abar_ph(aph443))
    ara = ab * PAR / DL
    pc = float(popt_c(ara, PAR))
    NPP = 0.66125 * pc * PAR / (PAR + 4.1) * zeu * DL
    if not full_output:
        return float(NPP)
    return dict(NPP=float(NPP), abar_ph=ab, ARA=ara, popt_c=pc, zeu=zeu, DL=DL)
