"""VGPM for the turbid waters of Ariake Bay of Tripathy et al. (2012).

Tripathy, Ishizaka, Siswanto, Shibata & Mino (2012) tested the VGPM against 13C
incubations in Ariake Bay, a turbid, macrotidal bay in southwestern Japan. The VGPM
overestimated production 2-3 times, mostly because the Morel & Berthon (1989)
euphotic depth from Chl is far too deep in turbid water. Their regional version,
VGPM_AB, keeps the VGPM equation (their Eq. 4),

    IPP = 0.66125 P^B_opt E0 / (E0 + 4.1) Zeu Chl DL,

and changes two inputs:

* Zeu from remote sensing reflectance with the quasi-analytical algorithm (QAA;
  Lee et al. 2002, 2007), an input here.
* A constant P^B_opt, the median of the in situ values, 62.12 mg C (mg Chl)-1 d-1,
  because no environmental variable predicted it.

The paper also tuned the Chl algorithm (Tassan's) to the bay; that belongs to the
input, not the production model.

The median P^B_opt is a daily rate, from 24 h dawn-to-dawn incubations, while the
VGPM P^B_opt is hourly and multiplied by the day length. As in Behrenfeld &
Falkowski (1997), the daily rate is divided by the day length, so that
IPP = 0.66125 x 62.12 E0 / (E0 + 4.1) Zeu Chl and the day length drops out. Using
62.12 as an hourly rate would raise production by a factor of the day length.

Tripathy, S. C., Ishizaka, J., Siswanto, E., Shibata, T. & Mino, Y. (2012).
Modification of the vertically generalized production model for the turbid waters of
Ariake Bay, southwestern Japan. Estuar. Coast. Shelf Sci. 97, 66-77.

Units: PAR mol photons m-2 d-1, Chl mg m-3, Zeu m. Returns mg C m-2 d-1.
"""
import numpy as np

PBOPT_DAILY = 62.12


def tripathy12(PAR, chl, zeu, pbopt_daily=PBOPT_DAILY, full_output=False):
    """Daily NPP of VGPM_AB.

    Parameters
    ----------
    PAR : float
        Daily PAR [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    zeu : float or array_like
        Euphotic depth [m], from QAA in the paper.
    pbopt_daily : float, optional
        Daily P^B_opt [mg C (mg Chl)-1 d-1]. Default 62.12.
    full_output : bool, optional
        Return a dict with ``NPP``, ``zeu`` and ``light`` (the VGPM light factor).

    Returns
    -------
    float, ndarray or dict
        Daily NPP [mg C m-2 d-1], an array for array input.
    """
    light = 0.66125 * PAR / (PAR + 4.1) if PAR > 0 else 0.0
    npp = light * pbopt_daily * np.asarray(zeu, float) * np.asarray(chl, float)
    npp = float(npp) if np.ndim(npp) == 0 else npp
    if full_output:
        return dict(NPP=npp, zeu=zeu, light=light)
    return npp
