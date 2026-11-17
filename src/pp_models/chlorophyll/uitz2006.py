"""
Phytoplankton size-class Chl profiles of Uitz, Claustre, Morel & Hooker (2006, JGR 111, C08005).

Stratified water: trophic class S1-S9 from surface Chl, then for each class (micro, nano,
pico) a dimensionless profile on zeta = z/Zeu,
    c_i(zeta) = Cb - s zeta + Cmax exp(-((zeta - zeta_max)/dzeta)^2)            (Eq. 7)
scaled by <Chl>_Zeu / Zeu, with <Chl>_Zeu = 36.1 Chl^0.357 (Chl <= 1) or 37.7 Chl^0.615
[mg m-2] (Table 4). Mixed water (Zeu < MLD): each class keeps its surface share (Table 6),
uniform with depth. Zeu from <Chl>_Zeu with Morel & Maritorena (2001).
"""
import numpy as np

from ..optics.euphotic import zeu_morel_maritorena2001

CLASSES = ("micro", "nano", "pico")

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


def class_profiles(chl, mld, z):
    """Chl(z) per class [mg m-3] and the regime ('stratified'/'mixed') and Zeu [m]."""
    ctot = chl_zeu_stratified(chl)
    zeu = zeu_morel_maritorena2001(ctot)
    if zeu < mld:                                                   # mixed water
        k = int(np.searchsorted(M_BOUNDS, chl))
        f = np.array(M_FRACTIONS[k]) / 100.0
        prof = {c: np.full(z.shape, chl * f[i]) for i, c in enumerate(CLASSES)}
        ctot_m = 42.1 * chl ** 0.538                                # Table 4, mixed
        return prof, "mixed", zeu_morel_maritorena2001(ctot_m)
    k = int(np.searchsorted(S_BOUNDS, chl))
    zeta = z / zeu
    scale = ctot / zeu
    prof = {}
    for c in CLASSES:
        cb, s, cmax, zm, dz = PROFILE[c][k]
        prof[c] = np.maximum(cb - s * zeta + cmax * np.exp(-((zeta - zm) / dz) ** 2), 0) * scale
    return prof, "stratified", zeu
