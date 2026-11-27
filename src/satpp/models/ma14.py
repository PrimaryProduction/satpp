"""Absorption-based model of Ma et al. (2014), with a nitracline-dependent yield.

Ma, Tao, Yang, Yu, Zhou, Ma & Li (2014) ran the absorption-based model of Lee et al.
(1996) globally from MODIS products for 2003-2010. Production at depth is the
spectrally averaged phytoplankton absorption times the PAR there, times a quantum
yield (their Eqs. 5-9):

    NPP(z)  = φ(z) ā_ph E(z) exp(-ν E(z))                         mol C m-3 d-1
    φ(z)    = φ_max(z) K_m / (K_m + E(z))                     (Kiefer & Mitchell 1983)
    ā_ph    = ∫ a_ph(λ) dλ / 300,  400-700 nm
    E(z)    = ∫ E_d(λ, 0) exp(-K_d(λ) z) dλ

with K_m = 10 mol photons m-2 d-1 and ν = 0.01 (mol photons m-2 d-1)-1. The maximum
yield rises below the nitracline z_NO3, the depth where nitrate + nitrite first
exceeds 0.5 µM (World Ocean Atlas climatology):

    φ_max = 0.03                                               z < z_NO3
    φ_max = 0.03 + 0.05 [1 - exp(-0.025 (z - z_NO3))]           z ≥ z_NO3

so φ_max approaches 0.08 mol C (mol photons)-1 deep below the nitracline. Column NPP
is integrated over the euphotic zone.

It differs from AbPM (Lee et al. 1996, Wu et al. 2024; the ``abpm`` module) in three
ways: the yield depends on the nitracline, a_ph enters as its 400-700 nm mean rather
than spectrally weighted by the light, and K_d(λ) comes from K_d(490) with Austin &
Petzold (1986) rather than from IOPs.

Choices this module makes where the paper does not give the detail:
  * a_ph(λ) from a_ph(443) with the Lee et al. (1998) spectral model, as in ``abpm``,
    or from band values (MODIS 412-667 nm) by linear interpolation, held constant
    outside the bands (``aph_bands``). The paper used the GIOP a_ph product.
  * The surface spectrum is the ASTM G173 PAR shape, renormalised, instead of the
    cloud-corrected SBDART spectrum (Ricchiazzi et al. 1998) of the paper. With ā_ph
    and a single surface spectrum, only the depth change of the light shape matters.
  * The euphotic depth, from the IOP-based product of Lee et al. (2007) in the paper,
    is the 1 % depth of E(z) unless given as ``zeu``.
  * a_ph is uniform with depth, as in the paper.

Ma, S., Tao, Z., Yang, X., Yu, Y., Zhou, X., Ma, W. & Li, Z. (2014). Estimation of
marine primary productivity from satellite-derived phytoplankton absorption data.
IEEE J. Sel. Top. Appl. Earth Obs. Remote Sens. 7, 3084-3092.

Units: PAR mol photons m-2 d-1, a_ph and K_d m-1, depths m. Returns mg C m-2 d-1.
"""
import numpy as np

from ..light.spectra import par_spectrum
from ..optics.attenuation import austin_petzold_1986
from ..optics.phytoplankton import aph_spectrum_lee1998

WAVELENGTHS = np.arange(400, 701, 5.0)
MODIS_BANDS = np.array([412.0, 443.0, 488.0, 531.0, 547.0, 667.0])
K_M, NU = 10.0, 0.01
PHI_0, PHI_DEEP, K_NO3 = 0.03, 0.05, 0.025


def phi_max(z, z_no3):
    """Maximum quantum yield against depth, Eq. (8).

    Parameters
    ----------
    z : array_like
        Depths [m].
    z_no3 : float
        Nitracline depth [m]; ``np.inf`` for none in the profile.

    Returns
    -------
    ndarray
        φ_max [mol C (mol photons)-1].
    """
    dz = np.maximum(np.asarray(z, float) - z_no3, 0.0)
    return PHI_0 + PHI_DEEP * (1 - np.exp(-K_NO3 * dz))


def aph_mean(aph_443=None, aph_bands=None, bands=MODIS_BANDS):
    """Spectral mean of a_ph over 400-700 nm, Eq. (5).

    Parameters
    ----------
    aph_443 : float, optional
        a_ph(443) [m-1], expanded with the Lee et al. (1998) spectral model.
    aph_bands : array_like, optional
        a_ph at `bands` [m-1]; used instead of `aph_443` when given.
    bands : array_like, optional
        Band centres [nm]. Default MODIS 412-667 nm.

    Returns
    -------
    float
        ā_ph [m-1].
    """
    if aph_bands is not None:
        a = np.interp(WAVELENGTHS, bands, aph_bands)
    else:
        a = aph_spectrum_lee1998(aph_443, WAVELENGTHS)
    return float(np.trapezoid(a, WAVELENGTHS) / 300.0)


def ma14(PAR, aph_443, kd490, z_no3=np.inf, zeu=None, aph_bands=None, dz=0.5,
         zmax=400.0, full_output=False):
    """Daily column NPP.

    Parameters
    ----------
    PAR : float
        Daily PAR [mol photons m-2 d-1].
    aph_443 : float
        a_ph(443) [m-1] (ignored when `aph_bands` is given).
    kd490 : float
        K_d(490) [m-1].
    z_no3 : float, optional
        Nitracline depth [m]. Default ``np.inf`` (φ_max = 0.03 throughout).
    zeu : float, optional
        Euphotic depth [m]; by default the 1 % depth of E(z).
    aph_bands : array_like, optional
        a_ph at the MODIS bands 412, 443, 488, 531, 547 and 667 nm [m-1].
    dz : float, optional
        Depth step [m].
    zmax : float, optional
        Deepest depth computed [m].
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP``, ``z``,
        ``E`` [mol photons m-2 d-1], ``phi``, ``phi_max``, ``pp_z`` [mg C m-3 d-1],
        ``aph_mean`` and ``zeu``.
    """
    if not PAR > 0:
        return dict(NPP=0.0) if full_output else 0.0
    abar = aph_mean(aph_443, aph_bands)
    wl = WAVELENGTHS
    kd = austin_petzold_1986(wl, kd490)
    z = np.arange(0.0, zmax + dz / 2, dz)
    E = np.trapezoid(PAR * par_spectrum(wl) * np.exp(-np.outer(z, kd)), wl, axis=1)
    if zeu is None:
        zeu = float(np.interp(-np.log(0.01), -np.log(E / E[0]), z))
    pmax = phi_max(z, z_no3)
    phi = pmax * K_M / (K_M + E)
    pp_z = 12000.0 * phi * abar * E * np.exp(-NU * E)
    m = z <= zeu
    zz = np.append(z[m], zeu)
    npp = float(np.trapezoid(np.append(pp_z[m], np.interp(zeu, z, pp_z)), zz))
    if full_output:
        return dict(NPP=npp, z=z, E=E, phi=phi, phi_max=pmax, pp_z=pp_z,
                    aph_mean=abar, zeu=zeu)
    return npp
