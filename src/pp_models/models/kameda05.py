"""
Two-phytoplankton community VGPM of Kameda & Ishizaka (2005, J. Oceanogr. 61, 663-672).
Depth-integrated VGPM with P^B_opt a function of SST and surface Chl, and a split into small
and large phytoplankton:

    IPP     = 0.66125 P^B_opt E0/(E0+4.1) Zeu Chl D_irr                                    (Eq. 1)
    P^B_opt = (0.071 T - 3.2e-3 T^2 + 3.0e-5 T^3) / Chl
              + (1.0 + 0.17 T - 2.5e-3 T^2 - 8.0e-5 T^3)                                    (Eq. 9)
    P^B_opt,large = 1.0 + 0.17 T - 2.5e-3 T^2 - 8.0e-5 T^3                                   (Eq. 12)
    P^B_opt,small = P^B_opt,large + (0.071 T - 3.2e-3 T^2 + 3.0e-5 T^3) / Chl_small          (Eq. 11)
    Chl = Chl_small + Chl_large, Chl_small constant (an upper envelope, Fig. 2; paper shows
    0.05-0.5 mg m-3)
Valid for 0-30 C and Chl > 0.05 mg m-3.

Sign of the cubic term: Eq. 9 as printed has +8.0e-5 T^3 in the large term, but Eqs. 11-12,
derived from it, have -8.0e-5, and only the minus sign reproduces Fig. 3 (P^B_opt ~ 2 at
30 C for Chl = 5; the plus sign gives 6). The minus sign is used.

Chl_small: if Chl <= Chl_small all Chl is small (Chl_large = 0). Default Chl_small = 0.2
mg m-3 (the middle envelope in Fig. 2); the paper requires the user to choose it.
Zeu from Morel & Berthon (1989) as in the VGPM (pp_models.optics.euphotic). Returns mg C m-2 d-1.
"""
import numpy as np

from ..astronomy.solar import daylength_hours
from ..optics.euphotic import zeu_morel_berthon1989


def _poly_small(T):
    return 0.071 * T - 3.2e-3 * T ** 2 + 3.0e-5 * T ** 3


def pbopt_large(T):
    return 1.0 + 0.17 * T - 2.5e-3 * T ** 2 - 8.0e-5 * T ** 3


def pbopt(T, chl):
    return _poly_small(T) / chl + pbopt_large(T)


def pbopt_small(T, chl_small):
    return pbopt_large(T) + _poly_small(T) / chl_small


def kameda05(PAR, chl, sst, lat, yd, chl_small=0.2, full_output=False):
    DL = daylength_hours(lat, yd)
    T = float(np.clip(sst, 0, 30))
    pb = float(pbopt(T, chl))
    zeu = float(zeu_morel_berthon1989(chl))
    light = 0.66125 * PAR / (PAR + 4.1)
    NPP = light * pb * zeu * chl * DL
    if not full_output:
        return float(NPP)
    cs = min(chl, chl_small)
    cl = chl - cs
    # the size split follows Eq. 4: P^B_opt Chl = P^B_s Chl_s + P^B_l Chl_l (exact when Chl > Chl_small)
    ps, pl = float(pbopt_small(T, chl_small)), float(pbopt_large(T))
    share_small = ps * cs / (ps * cs + pl * cl) if (ps * cs + pl * cl) > 0 else 1.0
    return dict(NPP=float(NPP), pbopt=pb, pbopt_small=ps, pbopt_large=pl, zeu=zeu, DL=DL,
                NPP_small=float(NPP * share_small), NPP_large=float(NPP * (1 - share_small)),
                chl_small=cs, chl_large=cl)
