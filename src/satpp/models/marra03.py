"""Marra et al. (2003) absorption-based primary production model.

Marra, Ho & Trees (2003) absorption-based algorithm (LDEO Technical Report, NASA
NAG5-11215), the PPARR3 entry that became OPAL (Marra et al. 2007). Port of the report's
Appendix 1 MATLAB routine (Cheng Ho, 2002):

    P(z)  = phi(z) a*ph(SST) Chl(z) E(z)                       (Eq. 2, daily)
    phi   = phi_max Kphi / (Kphi + E(z))   (Kiefer & Mitchell 1983; used in the code)
          or phi_max tanh(Kphi / E(z))     (Eq. 4, Bidigare et al. 1992)
    a*ph  = 0.00433 exp(0.08249 SST),        SST >= 12      (total pigment, Fig. 1)
          = 0.0105 + 0.0001 SST,              SST < 12
    a*ps  = 0.00433 exp(0.85 * 0.08249 SST),  SST >= 14.475  (photosynthetic only)
          = 0.0105 + 0.0001 SST,              SST < 14.475
    Kpar(z) = 0.04 + a*ph Chl(z) + 0.02    (water + phytoplankton + "other"), 2 m layers
    Chl(z)  = Chl0 + h/(sig sqrt(2 pi)) exp(-(z - zm)^2 / (2 sig^2)) / y
              (Chl0 > 0.4: h, sig, zm, y = 42, 50, 5, 20;  else 20, 18, 75, 1)
    Kphi = 10 mol photons m-2 d-1; phi_max = 0.03 in the code (0.06 in the text for the
    North Atlantic; 0.03-0.04 for the Arabian Sea).

a*ph(SST) sets light attenuation; a*ps sets the absorbed light that drives production.

Issues in the published code (and what this port does):
  * The integration depth `dp` is used but only defined in a commented-out line
    (dp = 50, i.e. all 50 layers to 98 m). The code also computes, but never uses, the
    1 % light layer `clp`. Default here: `zint="all"` (dp = 50); `zint="zeu"` stops at
    1 %.
  * Layer i is attenuated with Kpar of layer i rather than the mean over the layer.
    Kept.
  * Chl(z) for Chl0 > 0.4 adds a broad bump of only 42/50/sqrt(2pi)/20 = 0.017 mg m-3,
    so the profile is effectively uniform; for oligotrophic water it adds a 0.44 mg m-3
    maximum at 75 m, which can exceed the surface value tenfold.
  * Daily E(z) is used directly in the Kiefer-Mitchell term, so phi uses no diel cycle.
Units: PAR mol photons m-2 d-1, Chl mg m-3. Returns NPP in mg C m-2 d-1.
"""
import numpy as np

from ..physiology.quantum_yield import kiefer_mitchell, tanh_yield

K_W, K_X = 0.04, 0.02
K_PHI = 10.0
PHI_MAX = 0.03


def astar_total(sst):
    """Chl-specific absorption by all pigments as a function of temperature.

    Parameters
    ----------
    sst : float or array_like
        Temperature [degrees C].

    Returns
    -------
    float or ndarray
        a* [m2 (mg Chl)-1].
    """
    sst = np.asarray(sst, float)
    return np.where(sst < 12, 0.0105 + 0.0001 * sst, 0.00433 * np.exp(0.08249 * sst))


def astar_ps(sst):
    """Chl-specific absorption by photosynthetic pigments as a function of temperature.

    Parameters
    ----------
    sst : float or array_like
        Temperature [degrees C].

    Returns
    -------
    float or ndarray
        a*_ps [m2 (mg Chl)-1].
    """
    sst = np.asarray(sst, float)
    return np.where(sst < 14.475, 0.0105 + 0.0001 * sst,
                    0.00433 * np.exp(0.85 * 0.08249 * sst))


def chl_profile(chl0, z):
    """Chl profile of the published code: surface Chl plus a Gaussian peak.

    A shallow broad peak for Chl above 0.4 mg m-3, a deep narrow one otherwise.

    Parameters
    ----------
    chl0 : float
        Surface Chl [mg m-3].
    z : ndarray
        Depths [m].

    Returns
    -------
    ndarray
        Chl [mg m-3] at `z`.
    """
    if chl0 > 0.4:
        h, sig, zm, y = 42.0, 50.0, 5.0, 20.0
    else:
        h, sig, zm, y = 20.0, 18.0, 75.0, 1.0
    return (chl0 + (h / sig / np.sqrt(2 * np.pi))
            * np.exp(-(z - zm) ** 2 / 2 / sig ** 2) / y)


def quantum_yield(E, phi_max=PHI_MAX, k_phi=K_PHI, form="km"):
    """Quantum yield from daily light.

    Parameters
    ----------
    E : float or array_like
        Daily PAR at depth [mol photons m-2 d-1].
    phi_max : float, optional
        Maximum quantum yield [mol C (mol photons)-1]. Default 0.03.
    k_phi : float, optional
        Half-saturation or saturation PAR [mol photons m-2 d-1]. Default 10.
    form : {'km', 'tanh'}, optional
        Kiefer & Mitchell (default) or tanh form.

    Returns
    -------
    float or ndarray
        Quantum yield [mol C (mol photons)-1].
    """
    if form == "km":
        return kiefer_mitchell(E, phi_max, k_phi)
    if form == "tanh":
        return tanh_yield(E, phi_max, k_phi)
    raise ValueError(form)


def marra03(PAR, chl, sst, phi_max=PHI_MAX, k_phi=K_PHI, phi_form="km", zint="all",
            chl_profile_on=True, dz=2.0, nz=50, full_output=False):
    """Daily NPP of Marra et al. (2003) on the 2 m, 0-98 m grid of the published code.

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    sst : float
        Sea surface temperature [degrees C].
    phi_max : float, optional
        Maximum quantum yield [mol C (mol photons)-1]. Default 0.03.
    k_phi : float, optional
        Half-saturation PAR [mol photons m-2 d-1]. Default 10.
    phi_form : {'km', 'tanh'}, optional
        Form of the yield. Default 'km'.
    zint : {'all', 'zeu'}, optional
        Integrate over all 50 layers (default) or stop at 1 % light.
    chl_profile_on : bool, optional
        Use the published Chl profile (default) or uniform Chl.
    dz : float, optional
        Layer thickness [m]. Default 2.
    nz : int, optional
        Number of layers. Default 50.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP`` and ``z``,
        ``pp_z``, ``chl_z``, ``E``, ``phi``, ``kpar``, ``astar``, ``astar_ps`` and
        ``nlayers``.
    """
    z = np.arange(nz) * dz
    cz = chl_profile(chl, z) if chl_profile_on else np.full(nz, float(chl))
    kc, kcp = float(astar_total(sst)), float(astar_ps(sst))
    kpar = K_W + kc * cz + K_X
    E = np.empty(nz)
    E[0] = PAR
    for i in range(1, nz):
        E[i] = E[i - 1] * np.exp(-kpar[i] * dz)
    phi = quantum_yield(E, phi_max, k_phi, phi_form)
    prod = 12 * dz * phi * kcp * cz * E                     # g C m-2 per layer
    if zint == "all":
        n = nz
    elif zint == "zeu":
        below = np.nonzero(E / PAR < 0.01)[0] if PAR > 0 else []
        n = below[0] if len(below) else nz
    else:
        raise ValueError(zint)
    NPP = float(prod[:n].sum() * 1000.0)
    if not full_output:
        return NPP
    return dict(NPP=NPP, z=z, pp_z=prod / dz * 1000.0, chl_z=cz, E=E, phi=phi,
                kpar=kpar, astar=kc, astar_ps=kcp, nlayers=n)
