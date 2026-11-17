"""Uitz et al. (2010) class-specific primary production model.

Class-specific primary production of Uitz, Claustre, Gentili & Stramski (2010, GBC 24,
GB3016): the Morel (1991) model applied separately to micro-, nano- and
picophytoplankton, with class-specific Chl profiles (Uitz et al. 2006, JGR 111, C08005)
and class-specific, depth-dependent photophysiology (Uitz et al. 2008, L&O 53, 614-630).
Total = sum of classes.

Chl profiles (Uitz et al. 2006):
  * Stratified water (Zeu < MLD is "mixed"): trophic class S1-S9 from surface Chl, then
    for each class i a dimensionless profile on zeta = z/Zeu
        c_i(zeta) = Cb - s zeta + Cmax exp(-((zeta - zeta_max)/dzeta)^2)         (Eq. 7)
    scaled by the euphotic-layer mean <Chl>_Zeu / Zeu, where
        <Chl>_Zeu = 36.1 Chl^0.357 (Chl <= 1) or 37.7 Chl^0.615 (Chl > 1)
                    [mg m-2] (Table 4)
  * Mixed water: each class keeps its surface share (Table 6, global mixed waters
    M1-M5), uniform with depth.
  * Zeu from <Chl>_Zeu with Morel & Maritorena (2001): 912.5 C^-0.839, or 426.3 C^-0.547
    when the first gives Zeu > 102 m (iterated, since <Chl>_Zeu and Zeu depend on each
    other only through the trophic class here).

Photophysiology (Uitz et al. 2008, Table 4, fitted on stratified waters):
    x_i(zeta) = x_i(0) exp(-s_i zeta)
    P^B_max: micro 4.26 (s 0.37), nano 2.94 (s 0.78), pico 3.75 (s 2.16)
             [mg C (mg Chl)-1 h-1]
    alpha^B: micro 0.032 (s 0.08), nano 0.026 (s -0.67), pico 0.007 (s -1.26)
             mg C (mg Chl)-1 h-1 (umol quanta m-2 s-1)-1
So picophytoplankton P^B_max falls ninefold from the surface to Zeu, and alpha^B of nano
and pico rises with depth (photoacclimation).

Substitution, stated plainly: Uitz et al. (2010) used Morel's spectral form with
class-specific a*(l) and phi_max whose coefficients are in a web appendix not available
here.
This module instead uses the class-specific P-E parameters of the same 2008 paper in a
broadband exponential P-E curve,
    P_i(z,t) = Chl_i(z) P^B_max,i [1 - exp(-alpha^B_i E0(z,t) / P^B_max,i)],
with E0 = Ed/0.8 from the spectral Case-1 light field of pp_models.optics.case1 driven
by the total Chl profile. No temperature dependence (as in Uitz et al. 2010).
Integration to 1.5 Zeu, as in the paper. Units: returns mg C m-2 d-1 (total, and per
class with full_output).
"""
import numpy as np

from ..astronomy.solar import daylength_hours, solar_cosine
from ..chlorophyll.uitz2006 import (  # noqa: F401
    CLASSES,
    M_BOUNDS,
    M_FRACTIONS,
    PROFILE,
    S_BOUNDS,
    chl_zeu_stratified,
    class_profiles,
)
from ..light.spectra import par_spectrum
from ..light.underwater import refracted_mu
from ..optics import case1
from ..optics.case1 import WAVELENGTHS
from ..optics.euphotic import zeu_morel_maritorena2001
from ..optics.phytoplankton import bricaud_astar  # noqa: F401
from ..physiology import pi_curves

PBMAX0 = dict(micro=4.26, nano=2.94, pico=3.75)
PBMAX_S = dict(micro=0.37, nano=0.78, pico=2.16)
ALPHA0 = dict(micro=0.032, nano=0.026, pico=0.007)
ALPHA_S = dict(micro=0.08, nano=-0.67, pico=-1.26)

def uitz10(PAR, chl, lat, yd, mld, sst=20.0, nt=24, dz=0.5, full_output=False):
    """Daily NPP of Uitz et al. (2010), summed over three size classes.

    Class Chl profiles from Uitz et al. (2006), class P-I parameters from Uitz et
    al. (2008) with an exponential curve, and the Case-1 spectral light field;
    integrated to 1.5 Zeu.

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    mld : float
        Mixed-layer depth [m].
    sst : float, optional
        Temperature for seawater scattering [degrees C]. Default 20.
    nt : int, optional
        Time steps over the day. Default 24.
    dz : float, optional
        Depth step [m]. Default 0.5.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP`` and the
        per-class ``NPP_*``, ``pp_z_*`` and ``chl_z_*``, the totals ``pp_z`` and
        ``chl_z`` on ``z``, ``regime``, ``zeu`` and ``DL``.
    """
    DL = daylength_hours(lat, yd)
    if PAR <= 0 or DL <= 0:
        return dict(NPP=0.0) if full_output else 0.0
    zeu0 = zeu_morel_maritorena2001(chl_zeu_stratified(chl))
    z = np.arange(0, 1.5 * max(zeu0, 1.0) + dz / 2, dz)
    prof, regime, zeu = class_profiles(chl, mld, z)
    z = np.arange(0, 1.5 * zeu + dz / 2, dz)
    prof, regime, zeu = class_profiles(chl, mld, z)
    ctotal = sum(prof.values())
    zeta = z / zeu
    wl = WAVELENGTHS
    frac = (np.arange(nt) + 0.5) / nt
    dt = DL / nt
    Ed0 = np.pi / 2 * PAR / DL * np.sin(np.pi * frac)                # mol m-2 h-1
    cosw = refracted_mu(solar_cosine(lat, yd, frac))
    S = par_spectrum(wl)
    Kd = np.stack([case1.kd(np.maximum(ctotal, 1e-4), cw, wl, sst) for cw in cosw])
    tau = np.concatenate([np.zeros((nt, 1, wl.size)),
                          np.cumsum(0.5 * (Kd[:, 1:] + Kd[:, :-1]) * dz, axis=1)],
                         axis=1)
    PARz = np.trapezoid(Ed0[:, None, None] * S * np.exp(-tau), wl, axis=2)   # (t, z)
    E0 = PARz / 0.8 / 3600e-6                                          # umol m-2 s-1
    out = {}
    for c in CLASSES:
        pmax = PBMAX0[c] * np.exp(-PBMAX_S[c] * zeta)
        alpha = ALPHA0[c] * np.exp(-ALPHA_S[c] * zeta)
        # mg C (mg Chl)-1 h-1
        pb = pi_curves.exponential(E0, alpha, pmax)
        pp_z = (prof[c] * pb).sum(axis=0) * dt                           # mg C m-3 d-1
        out[c] = pp_z
    pp_total = sum(out.values())
    NPP = float(np.trapezoid(pp_total, z))
    if not full_output:
        return NPP
    res = dict(NPP=NPP, z=z, pp_z=pp_total, regime=regime, zeu=zeu, chl_z=ctotal, DL=DL)
    for c in CLASSES:
        res["NPP_" + c] = float(np.trapezoid(out[c], z))
        res["pp_z_" + c] = out[c]
        res["chl_z_" + c] = prof[c]
    return res
