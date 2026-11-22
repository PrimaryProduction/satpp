"""Mixed-layer production model of Howard & Yoder (1997), and the Carr (2002) variant.

The Howard-Yoder-Ryan (HYR) model was the short-term MODIS productivity algorithm
(MOD27). Chl and temperature are taken as uniform in the mixed layer; production is a
saturating function of the mean light of the layer, times the layer depth. The
equations are those of Table 3 of the MODIS ATBD (Esaias 1996, ATBD-MOD-24), which
gives Howard (1995) "with minor corrections":

    alpha = 2.64                       mg C (mg Chl)-1 (W m-2)-1 d-1 (Platt et al. 1991)
    Pmax  = 24 exp(0.09 SST)           mg C (mg Chl)-1 d-1            (Eq. 1)
    Kpar  = 0.04 + 0.0088 Chl + 0.054 Chl^0.66   m-1   (Nelson & Smith 1991; Eq. 2)
    Ebar  = E0 (1 - exp(-Kpar h)) / (Kpar h)     W m-2                (Eq. 3)
    Ps    = Pmax Ebar / (Pmax / alpha + Ebar) Chl    mg C m-3 d-1     (Eq. 4)
    PP    = Ps h                                     mg C m-2 d-1     (Eq. 5)

with h the integration depth. Table 3 writes alpha as "1.1*24=2.64"; the text of the
ATBD also gives 2.64, an hourly 0.11 times 24, so 2.64 is used. The ATBD writes depth
as negative (z = -MLD); the signs
here are for a positive h. The C:Chl ratio of 60 that the ATBD lists is not used in
any of the equations. E0 is the 24-h mean PAR in W m-2, as for the daily insolation of
Bishop & Rossow (1991) that Howard used; it is converted here from mol photons m-2 d-1
with 4.6 umol J-1 (`pp_models.units.W_TO_EINST_H`). Because alpha and Pmax are hourly
rates times 24, the 24-h mean light is the consistent choice.

`depth="mld"` integrates over the mixed layer, as in the original model (PPARR3 model
#11; Saba et al. 2011 model 2). `depth="zeu"` is the variant of Carr (2002, Eqs. 1-4;
PPARR3 model #13; Saba et al. 2011 model 3): the same equations integrated to the 1 %
light depth of the Nelson & Smith K_PAR, D = ln(100) / K_PAR, chosen because mixed-layer
depths were not available for the coastal ocean. The round-robin descriptions call this
the euphotic depth "as defined in Behrenfeld & Falkowski (1997)"; Carr (2002) itself
uses ln(100) / K_PAR.

References
----------
Howard, K. L. & Yoder, J. A. (1997). Contribution of the subtropical oceans to global
primary production. In COSPAR Colloquium on Space Remote Sensing of Subtropical
Oceans, Pergamon, 157-168.
Esaias, W. E. (1996). Algorithm Theoretical Basis Document for MODIS product MOD-27,
ocean primary productivity (ATBD-MOD-24). NASA GSFC.
Carr, M.-E. (2002). Estimation of potential productivity in Eastern Boundary
Currents using remote sensing. Deep-Sea Res. II 49, 59-80.
Nelson, D. M. & Smith, W. O. (1991). Sverdrup revisited. Limnol. Oceanogr. 36,
1650-1661.

Units: PAR mol photons m-2 d-1, Chl mg m-3, SST degrees C, MLD m. Returns mg C m-2 d-1.
"""
import numpy as np

from ..units import W_TO_EINST_H

ALPHA = 2.64
C_TO_CHL = 60.0


def pmax(sst):
    """Light-saturated rate of the HYR model (ATBD Eq. 1).

    Parameters
    ----------
    sst : float or array_like
        Temperature [degrees C].

    Returns
    -------
    ndarray
        Pmax [mg C (mg Chl)-1 d-1].
    """
    return 24.0 * np.exp(0.09 * np.asarray(sst, float))


def kpar_nelson_smith(chl):
    """Diffuse attenuation of PAR from Chl (Nelson & Smith 1991; ATBD Eq. 2).

    Parameters
    ----------
    chl : float or array_like
        Chl [mg m-3].

    Returns
    -------
    ndarray
        K_PAR [m-1].
    """
    chl = np.asarray(chl, float)
    return 0.04 + 0.0088 * chl + 0.054 * chl ** 0.66


def par_to_watts(PAR):
    """24-h mean PAR in W m-2 from daily PAR in mol photons m-2 d-1.

    Parameters
    ----------
    PAR : float or array_like
        Daily PAR [mol photons m-2 d-1].

    Returns
    -------
    ndarray
        24-h mean PAR [W m-2], with 4.6 umol photons per J.
    """
    return np.asarray(PAR, float) / (24.0 * W_TO_EINST_H)


def howard_yoder(PAR, chl, sst, mld, depth="mld", full_output=False):
    """Daily NPP of the Howard & Yoder (1997) mixed-layer model.

    ``PP = h Chl Pmax Ebar / (Pmax / alpha + Ebar)``, with ``Ebar`` the mean light
    over the integration depth ``h``.

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    chl : float
        Surface Chl, taken as uniform over the integration depth [mg m-3].
    sst : float
        Sea surface temperature [degrees C].
    mld : float
        Mixed-layer depth [m].
    depth : {'mld', 'zeu'}, optional
        Integration depth: the mixed layer (Howard & Yoder 1997, default) or the
        1 % light depth ln(100) / K_PAR (the Carr 2002 variant).
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP``, ``h``,
        ``kpar``, ``E0`` and ``Ebar`` [W m-2], ``pmax``, ``Ek`` [W m-2] and ``Ps``
        [mg C m-3 d-1].
    """
    k = float(kpar_nelson_smith(chl))
    if depth == "mld":
        h = float(mld)
    elif depth == "zeu":
        h = np.log(100.0) / k
    else:
        raise ValueError(f"depth must be 'mld' or 'zeu', not {depth!r}")
    e0 = float(par_to_watts(PAR))
    ebar = e0 * (1.0 - np.exp(-k * h)) / (k * h)
    pm = float(pmax(sst))
    ps = pm * ebar / (pm / ALPHA + ebar) * chl
    npp = ps * h
    if not full_output:
        return float(npp)
    return dict(NPP=float(npp), h=h, kpar=k, E0=e0, Ebar=float(ebar), pmax=pm,
                Ek=pm / ALPHA, Ps=float(ps))
