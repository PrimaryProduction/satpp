"""Photoacclimation of the light-saturation parameter.

`ek_prime` is the Arrigo et al. (2008) relation, also used by Bélanger et al.
(2013).
"""
import numpy as np

EKMAX_UMOL = 80.0    # umol m-2 s-1


def ek_prime(pur_star_umol, ekmax=EKMAX_UMOL):
    """Photoacclimated saturation irradiance Ek' (Arrigo et al. 2008, Eqs. 13-14).

    Parameters
    ----------
    pur_star_umol : float or array_like
        Photoperiod-mean PUR [umol photons m-2 s-1].
    ekmax : float, optional
        Maximum Ek' [umol photons m-2 s-1]. Default 80.

    Returns
    -------
    float or ndarray
        Ek' [umol photons m-2 s-1].
    """
    B = np.exp(1.089 - 2.12 * np.log10(ekmax))
    return ekmax / (1 + 2 * np.exp(-B * np.asarray(pur_star_umol, float)))
