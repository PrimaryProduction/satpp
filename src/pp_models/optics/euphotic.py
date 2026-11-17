"""
Euphotic depth (1 % of surface PAR) from Chl.

zeu_morel_berthon1989      from surface Chl via the Morel & Berthon (1989) Ctot relations
                           (used by the VGPM family)
zeu_morel_maritorena2001   from the column Chl content Ctot [mg m-2] (Morel & Maritorena 2001)
"""
import numpy as np


def zeu_morel_berthon1989(chl):
    """Euphotic depth [m] from surface Chl [mg m-3] (Morel & Berthon 1989, as in the VGPM)."""
    chl = np.asarray(chl, float)
    ctot = np.where(chl < 1, 38.0 * chl ** 0.425, 40.2 * chl ** 0.507)
    z = 200.0 * ctot ** -0.293
    return np.where(z <= 102.0, 568.2 * ctot ** -0.746, z)


def zeu_morel_maritorena2001(ctot):
    """Euphotic depth [m] from the Chl content of the euphotic layer Ctot [mg m-2]."""
    z = 912.5 * ctot ** -0.839
    return 426.3 * ctot ** -0.547 if z > 102 else z
