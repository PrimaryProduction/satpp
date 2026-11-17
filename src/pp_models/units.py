"""Unit conversion factors used across the package.

Attributes
----------
UMOL_S_TO_MOL_D : float
    umol m-2 s-1 sustained for a day to mol m-2 d-1.
UMOL_S_TO_MOL_H : float
    umol m-2 s-1 to mol m-2 h-1.
EINST_H_TO_UMOL_S : float
    Einst m-2 h-1 to umol m-2 s-1.
MGC_H_PER_UMOLC_S : float
    umol C m-3 s-1 to mg C m-3 h-1.
MG_C_PER_MOL_C : float
    mg of carbon per mol.
W_TO_EINST_H : float
    W m-2 of PAR to Einst m-2 h-1 (legacy PSM factor).
"""

# 1 umol m-2 s-1 sustained for 24 h = 0.0864 mol m-2 d-1
UMOL_S_TO_MOL_D = 0.0864
UMOL_S_TO_MOL_H = 3600e-6              # umol m-2 s-1 -> mol m-2 h-1
EINST_H_TO_UMOL_S = 1e6 / 3600.0       # Einst m-2 h-1 -> umol m-2 s-1
MGC_H_PER_UMOLC_S = 43.2               # umol C m-3 s-1 -> mg C m-3 h-1
MG_C_PER_MOL_C = 12000.0
W_TO_EINST_H = 2.77 * 36.0 / 6022.0    # legacy PSM: W m-2 -> Einst m-2 h-1 (PAR)
