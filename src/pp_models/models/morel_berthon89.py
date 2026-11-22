"""Light-utilisation (psi*) model of Morel & Berthon (1989).

The simplest physical model in the Morel family, and the "global equation" with which
Antoine et al. (1996, GBC 10, 57) open their global estimate. The energy stored by
photosynthesis is a fixed fraction of the light incident on the euphotic layer, set by
the Chl content of that layer and a cross section per unit of Chl:

    PSR = PAR(0+) <Chl>_tot psi*                                       (Eq. 7)
    P   = PSR / J_C,  J_C = 39 J (mg C)-1                              (Eq. 8)
    psi* = 0.07 m2 (g Chl)-1   (the mean of Morel 1978)
    <Chl>_tot = 38.0 Chl^0.425 (Chl < 1) or 40.2 Chl^0.507  (mg m-2, Eqs. 2b-c)

with PAR(0+) the daily PAR in J m-2. There is no temperature, no depth coordinate and
no light saturation; light enters linearly. Antoine & Morel (1996) and Antoine et al.
(1996) keep Eq. 8 but take psi* from look-up tables of the full Morel (1991) model,
where it falls with increasing light and rises with temperature; with that psi* the
model is `pp_models.models.morel91`. This module keeps the constant psi* of Morel &
Berthon (1989).

PAR is converted from photons to energy with 4.6 umol J-1
(`pp_models.units.W_TO_EINST_H`).

Morel, A. & Berthon, J.-F. (1989). Surface pigments, algal biomass profiles, and
potential production of the euphotic layer: relationships reinvestigated in view of
remote-sensing applications. Limnol. Oceanogr. 34, 1545-1562.

Units: PAR mol photons m-2 d-1, Chl mg m-3. Returns mg C m-2 d-1.
"""
import numpy as np

from ..units import W_TO_EINST_H

PSI_STAR = 0.07e-3      # m2 (mg Chl)-1
J_C = 39.0              # J (mg C)-1
J_PER_MOL = 3600.0 / W_TO_EINST_H


def chl_tot(chl):
    """Chl content of the euphotic layer from surface Chl (Morel & Berthon 1989).

    Parameters
    ----------
    chl : float or array_like
        Surface Chl [mg m-3].

    Returns
    -------
    ndarray
        <Chl>_tot [mg m-2].
    """
    chl = np.asarray(chl, float)
    return np.where(chl < 1, 38.0 * chl ** 0.425, 40.2 * chl ** 0.507)


def morel_berthon89(PAR, chl, psi_star=PSI_STAR, full_output=False):
    """Daily NPP of the constant-psi* model.

    ``P = PAR(0+) <Chl>_tot psi* / 39``.

    Parameters
    ----------
    PAR : float or array_like
        Daily PAR just above the surface [mol photons m-2 d-1].
    chl : float or array_like
        Surface Chl [mg m-3].
    psi_star : float, optional
        Cross section for photosynthesis [m2 (mg Chl)-1]. Default 7e-5.
    full_output : bool, optional
        Return a dict with ``NPP``, ``chl_tot`` and ``PAR_J`` instead of NPP alone.

    Returns
    -------
    float, ndarray or dict
        Daily NPP [mg C m-2 d-1].
    """
    par_j = np.asarray(PAR, float) * J_PER_MOL
    ct = chl_tot(chl)
    npp = par_j * ct * psi_star / J_C
    npp = float(npp) if np.ndim(npp) == 0 else npp
    if not full_output:
        return npp
    return dict(NPP=npp, chl_tot=ct, PAR_J=par_j)
