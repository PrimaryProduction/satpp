"""
Photoacclimation of the light-saturation parameter.

ek_prime   Ek' [umol m-2 s-1] from the photoperiod-mean PUR* (Arrigo et al. 2008, Eqs. 13-14),
           also used by Belanger et al. (2013)
"""
import numpy as np

EKMAX_UMOL = 80.0    # umol m-2 s-1


def ek_prime(pur_star_umol, ekmax=EKMAX_UMOL):
    """Photoacclimated Ek' [umol m-2 s-1] from the photoperiod-mean PUR*."""
    B = np.exp(1.089 - 2.12 * np.log10(ekmax))
    return ekmax / (1 + 2 * np.exp(-B * np.asarray(pur_star_umol, float)))
