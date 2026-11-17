"""
Temperature dependence of maximum growth.

eppley_gmax   G = G0 exp(r T), G0 = 0.59 d-1, r = 0.0633 C-1 (Eppley 1972 as in Arrigo et al. 2008)
"""
import numpy as np

G0 = 0.59            # d-1
R_T = 0.0633         # C-1


def eppley_gmax(sst, g0=G0, r=R_T):
    """Maximum net growth rate [d-1]."""
    return g0 * np.exp(r * np.asarray(sst, float))
