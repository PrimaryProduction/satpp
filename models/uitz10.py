"""
Class-specific primary production of Uitz, Claustre, Gentili & Stramski (2010, GBC 24,
GB3016): the Morel (1991) model applied separately to micro-, nano- and picophytoplankton,
with class-specific Chl profiles (Uitz et al. 2006, JGR 111, C08005) and class-specific,
depth-dependent photophysiology (Uitz et al. 2008, L&O 53, 614-630). Total = sum of classes.

Chl profiles (Uitz et al. 2006):
  * Stratified water (Zeu < MLD is "mixed"): trophic class S1-S9 from surface Chl, then for
    each class i a dimensionless profile on zeta = z/Zeu
        c_i(zeta) = Cb - s zeta + Cmax exp(-((zeta - zeta_max)/dzeta)^2)            (Eq. 7)
    scaled by the euphotic-layer mean <Chl>_Zeu / Zeu, where
        <Chl>_Zeu = 36.1 Chl^0.357 (Chl <= 1) or 37.7 Chl^0.615 (Chl > 1)   [mg m-2] (Table 4)
  * Mixed water: each class keeps its surface share (Table 6, global mixed waters M1-M5),
    uniform with depth.
  * Zeu from <Chl>_Zeu with Morel & Maritorena (2001): 912.5 C^-0.839, or 426.3 C^-0.547
    when the first gives Zeu > 102 m (iterated, since <Chl>_Zeu and Zeu depend on each other
    only through the trophic class here).

Photophysiology (Uitz et al. 2008, Table 4, fitted on stratified waters):
    x_i(zeta) = x_i(0) exp(-s_i zeta)
    P^B_max: micro 4.26 (s 0.37), nano 2.94 (s 0.78), pico 3.75 (s 2.16)   mg C (mg Chl)-1 h-1
    alpha^B: micro 0.032 (s 0.08), nano 0.026 (s -0.67), pico 0.007 (s -1.26)
             mg C (mg Chl)-1 h-1 (umol quanta m-2 s-1)-1
So picophytoplankton P^B_max falls ninefold from the surface to Zeu, and alpha^B of nano and
pico rises with depth (photoacclimation).

Substitution, stated plainly: Uitz et al. (2010) used Morel's spectral form with
class-specific a*(l) and phi_max whose coefficients are in a web appendix not available here.
This module instead uses the class-specific P-E parameters of the same 2008 paper in a
broadband exponential P-E curve,
    P_i(z,t) = Chl_i(z) P^B_max,i [1 - exp(-alpha^B_i E0(z,t) / P^B_max,i)],
with E0 = Ed/0.8 from the spectral Case-1 light field of models/common.py driven by the
total Chl profile. No temperature dependence (as in Uitz et al. 2010). Integration to
1.5 Zeu, as in the paper. Units: returns mg C m-2 d-1 (total, and per class with full_output).
"""
import numpy as np

from . import common

CLASSES = ("micro", "nano", "pico")
PBMAX0 = dict(micro=4.26, nano=2.94, pico=3.75)
PBMAX_S = dict(micro=0.37, nano=0.78, pico=2.16)
ALPHA0 = dict(micro=0.032, nano=0.026, pico=0.007)
ALPHA_S = dict(micro=0.08, nano=-0.67, pico=-1.26)

# Uitz et al. (2006) Table 3 (Chl_surf bounds of S1..S9) and Table 5 (profile parameters
# Cb, s, Cmax, zeta_max, dzeta per class)
S_BOUNDS = [0.04, 0.08, 0.12, 0.2, 0.3, 0.4, 0.8, 2.2]
PROFILE = {
    "micro": [(0.036, 0.020, 0.122, 1.012, 0.532), (0.071, 0.020, 0.173, 0.885, 0.406),
              (0.076, 0.021, 0.126, 0.835, 0.424), (0.071, 0.021, 0.160, 0.776, 0.546),
              (0.145, 0.050, 0.163, 0.700, 0.479), (0.173, 0.044, 0.161, 0.600, 0.508),
              (0.237, 0.077, 0.158, 0.521, 0.543), (0.331, 0.105, 0.278, 0.451, 0.746),
              (0.891, 0.302, 0.000, 0.277, 1.014)],
    "nano": [(0.138, 0.033, 0.764, 0.980, 0.451), (0.129, 0.014, 0.589, 0.899, 0.454),
             (0.142, 0.000, 0.463, 0.872, 0.526), (0.192, 0.037, 0.400, 0.782, 0.535),
             (0.188, 0.055, 0.418, 0.650, 0.640), (0.331, 0.132, 0.294, 0.501, 0.516),
             (0.201, 0.084, 0.350, 0.402, 0.724), (0.227, 0.081, 0.198, 0.181, 0.690),
             (0.171, 0.000, 0.088, 0.375, 0.352)],
    "pico": [(0.222, 0.114, 0.906, 0.970, 0.352), (0.242, 0.109, 0.627, 0.977, 0.427),
             (0.254, 0.099, 0.437, 0.969, 0.634), (0.271, 0.100, 0.255, 0.858, 0.637),
             (0.159, 0.052, 0.176, 0.574, 0.650), (0.176, 0.071, 0.129, 0.458, 0.626),
             (0.009, 0.000, 0.251, 0.239, 0.943), (0.094, 0.040, 0.109, 0.187, 0.618),
             (0.051, 0.023, 0.000, 0.052, 0.417)],
}
# Uitz et al. (2006) Table 6, global mixed waters (Southern waters excluded): f in %
M_BOUNDS = [0.4, 0.8, 1.0, 4.0]
M_FRACTIONS = [(18.0, 50.7, 31.2), (24.1, 49.8, 26.2), (28.1, 57.2, 14.7),
               (52.2, 38.1, 9.7), (90.9, 5.3, 3.7)]


def chl_zeu_stratified(chl):
    return 36.1 * chl ** 0.357 if chl <= 1 else 37.7 * chl ** 0.615


def zeu_morel_maritorena(ctot):
    z = 912.5 * ctot ** -0.839
    return 426.3 * ctot ** -0.547 if z > 102 else z


def class_profiles(chl, mld, z):
    """Chl(z) per class [mg m-3] and the regime ('stratified'/'mixed') and Zeu [m]."""
    ctot = chl_zeu_stratified(chl)
    zeu = zeu_morel_maritorena(ctot)
    if zeu < mld:                                                   # mixed water
        k = int(np.searchsorted(M_BOUNDS, chl))
        f = np.array(M_FRACTIONS[k]) / 100.0
        prof = {c: np.full(z.shape, chl * f[i]) for i, c in enumerate(CLASSES)}
        ctot_m = 42.1 * chl ** 0.538                                # Table 4, mixed
        return prof, "mixed", zeu_morel_maritorena(ctot_m)
    k = int(np.searchsorted(S_BOUNDS, chl))
    zeta = z / zeu
    scale = ctot / zeu
    prof = {}
    for c in CLASSES:
        cb, s, cmax, zm, dz = PROFILE[c][k]
        prof[c] = np.maximum(cb - s * zeta + cmax * np.exp(-((zeta - zm) / dz) ** 2), 0) * scale
    return prof, "stratified", zeu


def uitz10(PAR, chl, lat, yd, mld, sst=20.0, nt=24, dz=0.5, full_output=False):
    DL = common.daylength_hours(lat, yd)
    if PAR <= 0 or DL <= 0:
        return dict(NPP=0.0) if full_output else 0.0
    zeu0 = zeu_morel_maritorena(chl_zeu_stratified(chl))
    z = np.arange(0, 1.5 * max(zeu0, 1.0) + dz / 2, dz)
    prof, regime, zeu = class_profiles(chl, mld, z)
    z = np.arange(0, 1.5 * zeu + dz / 2, dz)
    prof, regime, zeu = class_profiles(chl, mld, z)
    ctotal = sum(prof.values())
    zeta = z / zeu
    wl = common.WAVELENGTHS
    frac = (np.arange(nt) + 0.5) / nt
    dt = DL / nt
    Ed0 = np.pi / 2 * PAR / DL * np.sin(np.pi * frac)                # mol m-2 h-1
    cosw = common.refracted_mu(common.solar_cosine(lat, yd, frac))
    S = common.surface_spectrum(wl)
    Kd = np.stack([common.kd_case1(np.maximum(ctotal, 1e-4), cw, wl, sst) for cw in cosw])
    tau = np.concatenate([np.zeros((nt, 1, wl.size)),
                          np.cumsum(0.5 * (Kd[:, 1:] + Kd[:, :-1]) * dz, axis=1)], axis=1)
    PARz = np.trapezoid(Ed0[:, None, None] * S * np.exp(-tau), wl, axis=2)   # (t, z)
    E0 = PARz / 0.8 / 3600e-6                                          # umol m-2 s-1
    out = {}
    for c in CLASSES:
        pmax = PBMAX0[c] * np.exp(-PBMAX_S[c] * zeta)
        alpha = ALPHA0[c] * np.exp(-ALPHA_S[c] * zeta)
        pb = pmax * (1 - np.exp(-alpha * E0 / pmax))                     # mg C (mg Chl)-1 h-1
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
