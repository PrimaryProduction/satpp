"""Temperature dependence of maximum growth."""
import numpy as np

G0 = 0.59            # d-1
R_T = 0.0633         # C-1


def eppley_gmax(sst, g0=G0, r=R_T):
    """Maximum growth rate, ``G0 exp(r T)`` (Eppley 1972, as in Arrigo et al. 2008).

    Parameters
    ----------
    sst : float or array_like
        Temperature [degrees C].
    g0 : float, optional
        Rate at 0 degrees C [d-1]. Default 0.59.
    r : float, optional
        Temperature coefficient [degrees C-1]. Default 0.0633.

    Returns
    -------
    float or ndarray
        Maximum growth rate [d-1].
    """
    return g0 * np.exp(r * np.asarray(sst, float))
