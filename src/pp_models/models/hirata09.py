"""Hirata et al. (2009) size-class primary production model.

Surface, size-class photosynthetic rate from phytoplankton absorption (Hirata, Hardman-
Mountford, Barlow, Lamont, Brewin, Smyth & Aiken 2009, Prog. Oceanogr. 83, 393-397).

    PR = Phi integral E0 a_ph dl = p abar_ph,   p = 300 Phi E0bar             (Eqs. 1-2)
    abar_ph = B a_ph(443),  B = 0.43 (Benguela; 0.42 globally, NOMAD)
    PR = A abar_ph - D = C a_ph(443) - D,  A = 0.51, D = 0.0011, C = A B = 0.22  (Eq. 3)
PR in mol C m-3 d-1. A and D are the Equatorial Pacific regression of Marra et al.
(2007).

This is a SURFACE model only (< 10 m). The paper says explicitly that p depends on depth
and that the linear relation does not hold through the water column, so it is not
depth-resolved, although the search file lists it among depth-resolved models. Size
classes come from the absorption-based dominance classification of Hirata et al. (2008),
not reproduced here; the rate itself does not depend on the class (p is kept constant
across classes in the paper).
Returns the surface rate in mg C m-3 d-1.
"""
import numpy as np

A, B, D = 0.51, 0.43, 0.0011


def hirata09(aph443, B_ratio=B, full_output=False):
    """Surface production from phytoplankton absorption (Hirata et al. 2009).

    Parameters
    ----------
    aph443 : float or array_like
        Phytoplankton absorption at 443 nm [m-1].
    B_ratio : float, optional
        Ratio of the mean absorption to aph(443). Default 0.43 (Benguela).
    full_output : bool, optional
        Also return the mean absorption.

    Returns
    -------
    float, ndarray or dict
        Surface production [mg C m-3 d-1]. With `full_output`, a dict with ``PR``
        and ``abar_ph``.
    """
    abar = B_ratio * np.asarray(aph443, float)
    pr = np.maximum(A * abar - D, 0.0) * 12000.0              # mg C m-3 d-1
    if not full_output:
        return float(pr) if np.ndim(pr) == 0 else pr
    return dict(PR=pr, abar_ph=abar)
