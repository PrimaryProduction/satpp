"""Kiefer & Mitchell (1983) quantum-yield primary production model.

Kiefer & Mitchell (1983, L&O 28, 770-776) steady-state growth model, applied down a
water column as the simplest absorption x quantum-yield primary production model. It is
the quantum-yield core of AbPM (Lee et al. 1996), Marra et al. (2003) and Zoffoli et al.
(2018).

Table 1 of the paper:
    mu + r = phi a*_Chl (Chl/C) E0                        (1)  gross specific production
    phi    = phi_m K_phi / (K_phi + E0)                               (2)
    r      = a1 + b1 mu                                               (3)  respiration
    phi_m = 0.06 mol C (mol quanta)-1, K_phi = 10 mol quanta m-2 d-1,
    a*_Chl = 17 m2 (g Chl)-1 = 0.017 m2 (mg Chl)-1, a1 = 0.046 d-1, b1 = 0.20
E0 is the daily scalar irradiance. The constants were fitted to the diatom Thalassiosira
weissflogii in culture; using them for natural assemblages is the step later models
took.

Volumetric gross production is P_g(z) = phi(E0(z)) a* Chl(z) E0(z) (Eq. 1 times C). Net
production follows from Eq. 3: mu C = (P_g - a1 C) / (1 + b1); it needs carbon biomass,
given here as a Chl:C ratio (g/g) when net production is wanted.

Choices made here (the paper is a culture model, not a satellite algorithm):
  * E0(z) = PAR exp(-K_PAR z) / mu, mu = 0.8 converting downwelling to scalar
    irradiance; K_PAR from Kd(490) (Morel et al. 2007), Kd(490) from Chl (Morel &
    Maritorena 2001) unless given.
  * Uniform Chl, integration to the 1 % light depth.
Units: PAR mol photons m-2 d-1, Chl mg m-3. Returns mg C m-2 d-1.
"""
import numpy as np

from ..optics.attenuation import kd490_morel_maritorena2001, kdpar_morel2007
from ..physiology.quantum_yield import kiefer_mitchell as km_yield

PHI_M = 0.06
K_PHI = 10.0
ASTAR = 0.017       # m2 (mg Chl)-1
A1, B1 = 0.046, 0.20


def quantum_yield(E0, phi_m=PHI_M, k_phi=K_PHI):
    """Kiefer & Mitchell (1983) quantum yield from daily light.

    Parameters
    ----------
    E0 : float or array_like
        Daily scalar PAR [mol photons m-2 d-1].
    phi_m : float, optional
        Maximum quantum yield [mol C (mol photons)-1]. Default 0.06.
    k_phi : float, optional
        Half-saturation PAR [mol photons m-2 d-1]. Default 10.

    Returns
    -------
    float or ndarray
        Quantum yield [mol C (mol photons)-1].
    """
    return km_yield(E0, phi_m, k_phi)


def kiefer_mitchell(PAR, chl, kd490=None, astar=ASTAR, phi_m=PHI_M, k_phi=K_PHI, mu=0.8,
                    chl_to_c=None, dz=0.25, full_output=False):
    """Daily production of Kiefer & Mitchell (1983).

    Gross production, or net production if `chl_to_c` is given.

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    kd490 : float, optional
        Kd(490) [m-1]. Default: from Chl (Morel & Maritorena 2001).
    astar : float, optional
        Chl-specific absorption [m2 (mg Chl)-1]. Default 0.017.
    phi_m : float, optional
        Maximum quantum yield [mol C (mol photons)-1]. Default 0.06.
    k_phi : float, optional
        Half-saturation PAR [mol photons m-2 d-1]. Default 10.
    mu : float, optional
        Mean cosine for scalar irradiance. Default 0.8.
    chl_to_c : float, optional
        Chl:C [g Chl (g C)-1] for the respiration term; without it gross production
        is returned.
    dz : float, optional
        Depth step [m]. Default 0.25.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily production [mg C m-2 d-1]. With `full_output`, a dict with ``NPP`` and
        ``GPP``, ``z``, ``pp_z``, ``gpp_z``, ``phi``, ``E0``, ``C``, ``kpar`` and
        ``zeu``.
    """
    if PAR <= 0:
        return dict(NPP=0.0, GPP=0.0) if full_output else 0.0
    kd490 = float(kd490_morel_maritorena2001(chl)) if kd490 is None else kd490
    kpar = float(kdpar_morel2007(kd490))
    zeu = np.log(100) / kpar
    z = np.arange(0, zeu + dz / 2, dz)
    z[-1] = min(z[-1], zeu)
    E0 = PAR * np.exp(-kpar * z) / mu
    phi = quantum_yield(E0, phi_m, k_phi)
    gpp_z = 12000.0 * phi * astar * chl * E0                     # mg C m-3 d-1
    GPP = float(np.trapezoid(gpp_z, z))
    if chl_to_c is None:
        NPP, npp_z, C = np.nan, None, None
    else:
        C = chl / chl_to_c                                         # mg C m-3
        npp_z = (gpp_z - A1 * C) / (1 + B1)
        NPP = float(np.trapezoid(npp_z, z))
    val = GPP if chl_to_c is None else NPP
    if not full_output:
        return val
    return dict(NPP=NPP, GPP=GPP, z=z, pp_z=gpp_z if npp_z is None else npp_z,
                gpp_z=gpp_z, E0=E0, phi=phi, kpar=kpar, zeu=zeu, C=C)
