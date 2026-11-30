"""Euphotic depth (1 % of surface PAR) from Chl.

Functions
---------
zeu_morel_berthon1989
    From surface Chl via the Morel & Berthon (1989) relations (VGPM family).
zeu_morel_maritorena2001
    From the Chl content of the euphotic layer (Morel & Maritorena 2001).
zeu_morel2007
    From surface Chl with the cubic of Morel et al. (2007), as in the OSU VGPM code.
"""
import numpy as np


def zeu_morel_berthon1989(chl):
    """Euphotic depth from surface Chl (Morel & Berthon 1989, as in the VGPM).

    Parameters
    ----------
    chl : float or array_like
        Surface Chl [mg m-3].

    Returns
    -------
    ndarray
        Euphotic depth [m].
    """
    chl = np.asarray(chl, float)
    ctot = np.where(chl < 1, 38.0 * chl ** 0.425, 40.2 * chl ** 0.507)
    z = 200.0 * ctot ** -0.293
    return np.where(z <= 102.0, 568.2 * ctot ** -0.746, z)


def zeu_morel_maritorena2001(ctot):
    """Euphotic depth from the Chl content of the euphotic layer.

    Parameters
    ----------
    ctot : float
        Chl integrated over the euphotic layer [mg m-2].

    Returns
    -------
    float
        Euphotic depth [m] (Morel & Maritorena 2001).
    """
    z = 912.5 * ctot ** -0.839
    return 426.3 * ctot ** -0.547 if z > 102 else z


def zeu_morel2007(chl):
    """Euphotic depth from surface Chl (Morel et al. 2007), as in the OSU VGPM code.

    ``log10 Zeu = 1.524 - 0.436 X - 0.0145 X^2 + 0.0186 X^3``, ``X = log10 Chl``. The
    coefficients are those of `opp_befa.c` on the Oregon State University Ocean
    Productivity site, which has used this form since February 2023.

    Parameters
    ----------
    chl : float or array_like
        Surface Chl [mg m-3].

    Returns
    -------
    ndarray
        Euphotic depth [m].
    """
    x = np.log10(np.asarray(chl, float))
    return 10.0 ** (1.524 - 0.436 * x - 0.0145 * x**2 + 0.0186 * x**3)
