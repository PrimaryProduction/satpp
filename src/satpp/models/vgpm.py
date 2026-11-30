"""VGPM vertically generalized production model (Behrenfeld & Falkowski 1997).

Vertically Generalized Production Model (Behrenfeld & Falkowski 1997, L&O 42, 1-20), as
in the OSU Ocean Productivity code before 2023. Depth-integrated; included because it
is the parent of DRPP (drpp.py), Kameda & Ishizaka (2005) and many regional
variants, and because its P^B_opt(SST) polynomial is the M1 option of DRPP.

    NPP     = 0.66125 P^B_opt(SST) [E0 / (E0 + 4.1)] Zeu Chl DL
    P^B_opt = 1.2956 + 2.749e-1 T + 6.17e-2 T^2 - 2.05e-2 T^3 + 2.462e-3 T^4
              - 1.348e-4 T^5 + 3.4132e-6 T^6 - 3.27e-8 T^7   [mg C (mg Chl)-1 h-1]
              (1.13 below -1 C, 4.00 above 28.5 C)
    Zeu     : Morel & Berthon (1989) from the integrated Chl
              Ctot = 38.0 Chl^0.425 (Chl < 1) or 40.2 Chl^0.507;  Zeu = 200 Ctot^-0.293,
              or 568.2 Ctot^-0.746 when that first estimate is <= 102 m

The OSU code (`opp_befa.c`) has taken Zeu from surface Chl with the Morel et al.
(2007) cubic since February 2023, log10 Zeu = 1.524 - 0.436 X - 0.0145 X^2
+ 0.0186 X^3 with X = log10 Chl, and sets P^B_opt to zero below -10 C.
``version='osu'`` follows that code. Its Zeu is shallower than Morel & Berthon
(1989) at high Chl (16 m against 20 m at 5 mg m-3) and deeper in clear water (106 m
against 97 m at 0.05 mg m-3).

Behrenfeld & Falkowski (1997) also give a depth-resolved form in which P^B(z)/P^B_opt
depends on relative light; DRPP (Sundararaman & Shanmugam 2023) is a refit of exactly
that idea, so the depth-resolved version is provided there.
Units: PAR (E0) mol photons m-2 d-1, Chl mg m-3, DL h. Returns mg C m-2 d-1.
"""
import numpy as np

from ..astronomy.solar import daylength_hours
from ..optics.euphotic import zeu_morel2007, zeu_morel_berthon1989

POLY = (1.2956, 2.749e-1, 6.17e-2, -2.05e-2, 2.462e-3, -1.348e-4, 3.4132e-6, -3.27e-8)


def pbopt(sst):
    """P^B_opt of the VGPM, a seventh-order polynomial in temperature.

    Parameters
    ----------
    sst : float or array_like
        Temperature [degrees C].

    Returns
    -------
    ndarray
        P^B_opt [mg C (mg Chl)-1 h-1]; 1.13 below -1 and 4.0 above 28.5 degrees C.
    """
    t = np.asarray(sst, float)
    p = sum(c * t ** k for k, c in enumerate(POLY))
    return np.where(t < -1, 1.13, np.where(t > 28.5, 4.0, p))


def vgpm(PAR, chl, sst, lat, yd, version="bf97", full_output=False):
    """Daily NPP of the VGPM (Behrenfeld & Falkowski 1997).

    ``NPP = 0.66125 P^B_opt E0 / (E0 + 4.1) Zeu Chl DL``.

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
    version : {'bf97', 'osu'}, optional
        'bf97' (default) takes Zeu from Morel & Berthon (1989), as in the paper.
        'osu' follows the current OSU code: Zeu from Morel et al. (2007) and
        P^B_opt = 0 below -10 degrees C.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP`` and
        ``pbopt``, ``zeu``, ``DL`` and ``light_factor``.
    """
    DL = daylength_hours(lat, yd)
    pb = float(pbopt(sst))
    if version == "osu":
        zeu = float(zeu_morel2007(chl))
        pb = 0.0 if sst < -10 else pb
    elif version == "bf97":
        zeu = float(zeu_morel_berthon1989(chl))
    else:
        raise ValueError(f"version must be 'bf97' or 'osu', not {version!r}")
    npp = 0.66125 * pb * PAR / (PAR + 4.1) * zeu * chl * DL
    if not full_output:
        return float(npp)
    return dict(NPP=float(npp), pbopt=pb, zeu=zeu, DL=DL,
                light_factor=0.66125 * PAR / (PAR + 4.1))
