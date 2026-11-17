
"""Phytoplankton size-class fractions of Chl (Brewin et al. 2010, 2015)."""
import numpy as np

cm_pn = 0.77
s_pn = 0.94 / cm_pn
cm_p = 0.13
s_p = 0.80 / cm_p

def brewin(chl):
    """Chl in pico-, nano- and microphytoplankton (Brewin et al. 2010).

    Parameters
    ----------
    chl : float or array_like
        Total Chl [mg m-3].

    Returns
    -------
    pico_chl, nano_chl, micro_chl : float or ndarray
        Chl in each size class [mg m-3], at least zero.

    References
    ----------
    Brewin, R. J. W. et al. (2010). A three-component model of phytoplankton size
    class for the Atlantic Ocean. Ecological Modelling, 221, 1472-1483.
    """
    #compute fractions
    pico_chl  = cm_p * (1.0 - np.exp(-s_p * chl))
    nano_chl  = cm_pn * (1.0 - np.exp(-s_pn * chl)) - pico_chl
    micro_chl = chl - (cm_pn * (1.0 - np.exp(-s_pn * chl)))
    pico_chl  = np.atleast_1d(np.where(pico_chl>=0,  pico_chl, 0))
    nano_chl  = np.atleast_1d(np.where(nano_chl>=0,  nano_chl, 0))
    micro_chl = np.atleast_1d(np.where(micro_chl>=0, micro_chl, 0))
    if not np.iterable(chl):
        pico_chl  = pico_chl.item()
        nano_chl  = nano_chl.item()
        micro_chl = micro_chl.item()
    return pico_chl, nano_chl, micro_chl
