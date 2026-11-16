"""
Zoffoli, Lee & Marra (2018, Front. Mar. Sci. 5:446) regional and dynamic quantum yield for
the absorption-based model (AbPM). PP = integral phi(z) a_ph(l) PAR_day(z,l) dl dz with the
Kiefer & Mitchell (1983) yield and no photoinhibition term:

    phi(z) = phi_m K_phi / (K_phi + PAR_day(z))                                       (Eq. 3)

Parameter sets (Table / Eqs. 8-11):
    "hot"          phi_m = 0.0395 (constant), K_phi = 0.215 PAR_day(0+) - 0.614          (Eq. 9)
    "bats"         phi_m = -0.1071 SST/20 + 0.1828 (<= 0.125),  K_phi = 0.51 PAR_day(0+) - 4.14 (Eqs. 10-11)
    "hot_static"   phi_m = 0.0395, K_phi = 9.5   (median modelled values)
    "bats_static"  phi_m = 0.060,  K_phi = 15.7
PAR_day(0+) is daily PAR above the surface. Eq. 8 (phi_m from SST at HOT) is printed but was
not used by the authors (R2 = 0.17), so it is not offered.

The light, absorption and Kd treatment is that of models/abpm.py (Lee et al. 1998 aph shape
from aph(443), Lee et al. 2005 Kd, daily integration to the 1 % light depth) with nu = 0. The
paper integrated to fixed depths (125 m at HOT, 120 m at BATS); `zeu_frac` controls the
cut-off here. The fits come from two subtropical stations and do not transfer elsewhere
without refitting.
"""
import numpy as np

from . import abpm

SETS = ("hot", "bats", "hot_static", "bats_static")


def parameters(region, PAR, sst):
    if region == "hot":
        return 0.0395, max(0.215 * PAR - 0.614, 1e-3)
    if region == "bats":
        return min(-0.1071 * sst / 20 + 0.1828, 0.125), max(0.51 * PAR - 4.14, 1e-3)
    if region == "hot_static":
        return 0.0395, 9.5
    if region == "bats_static":
        return 0.060, 15.7
    raise ValueError(region)


def zoffoli18(PAR, aph_443, adg_443, bbp_443, bbp_s, lat, yd, sst, region="bats",
              zeu_frac=0.01, full_output=False):
    phi_m, k_phi = parameters(region, PAR, sst)
    out = abpm.abpm(PAR, aph_443, adg_443, bbp_443, bbp_s, lat, yd, sst=sst, phi_m=phi_m,
                    K_phi=k_phi, nu=0.0, zeu_frac=zeu_frac, full_output=full_output)
    if not full_output:
        return out
    out.update(phi_m=phi_m, K_phi=k_phi, region=region, pp_z=out.get("npp_z"))
    return out
