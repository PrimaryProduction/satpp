"""VGPM tuned to Antarctic coastal waters (Dierssen, Vernet & Smith 2000).

Dierssen et al. (2000) fitted the depth-integrated VGPM form to Palmer LTER 14C data
west of the Antarctic Peninsula. It ran as model #8/9 in PPARR3 (Carr et al. 2006),
south of 50 S only. Depth enters only through the euphotic depth, like the VGPM:

    NPP  = P^B_opt D Zeu Chl F                         (Eq. 7)
    F    = E0 / (E0 + 11.77)                           (Eq. 6)
    Zeu  = 48.8 Chl^-0.36                              (Eq. 2)
    P^B_opt = 1.09 mg C (mg Chl)-1 h-1                 (median of the data, range 0.4-3)

with E0 the daily surface PAR [mol photons m-2 d-1] and D the photoperiod [h]. The paper
notes that a constant F = 0.64 costs about 5 % of the explained variance. Unlike the
VGPM there is no temperature dependence and no 0.66125 factor: the fitted light
function already carries the shape of the production profile.

The exponent of Eq. 2 is printed as 0.36 in the scan we could read, with the sign
illegible; -0.36 is used because Zeu must shoal with increasing Chl (48.8 m at
Chl = 1, 112 m at 0.1, 21 m at 10). Check against the printed paper.

Dierssen, H. M., Vernet, M. & Smith, R. C. (2000). Optimizing models for remotely
estimating primary production in Antarctic coastal waters. Antarctic Science 12,
20-32, doi:10.1017/S0954102000000043.

Units: PAR mol photons m-2 d-1, Chl mg m-3. Returns mg C m-2 d-1.
"""
import numpy as np

from ..astronomy.solar import daylength_hours

PBOPT = 1.09
EK = 11.77


def zeu_dierssen2000(chl):
    """Euphotic depth from surface Chl in Antarctic coastal waters (Eq. 2).

    Parameters
    ----------
    chl : float or array_like
        Surface Chl [mg m-3].

    Returns
    -------
    ndarray
        Euphotic depth [m].
    """
    return 48.8 * np.asarray(chl, float) ** -0.36


def dierssen00(PAR, chl, lat, yd, pbopt=PBOPT, constant_f=False, full_output=False):
    """Daily NPP of the Antarctic VGPM of Dierssen et al. (2000).

    ``NPP = P^B_opt D Zeu Chl E0 / (E0 + 11.77)``.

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
    pbopt : float, optional
        P^B_opt [mg C (mg Chl)-1 h-1]. Default 1.09, the median of the Palmer LTER
        data.
    constant_f : bool, optional
        Use the constant light factor F = 0.64 instead of Eq. 6.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP``, ``zeu``,
        ``DL``, ``F`` and ``pbopt``.
    """
    DL = daylength_hours(lat, yd)
    zeu = float(zeu_dierssen2000(chl))
    F = 0.64 if constant_f else PAR / (PAR + EK)
    # Zeu Chl = 48.8 Chl^0.64, written out so that Chl = 0 gives zero, not inf * 0
    npp = pbopt * DL * 48.8 * np.asarray(chl, float) ** 0.64 * F
    if not full_output:
        return float(npp)
    return dict(NPP=float(npp), zeu=zeu, DL=DL, F=F, pbopt=pbopt)
