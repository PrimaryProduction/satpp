"""
CbPM: the original Carbon-based Production Model (Behrenfeld, Boss, Siegel & Shea 2005, GBC
19, GB1006, doi:10.1029/2004GB002299). Depth-integrated; the parent of CbPM2 (cbpm.py).

    C         = 13000 (bbp(440) - 0.00035)                      phytoplankton carbon, mg C m-3
    Ig        = I0 exp(-k490 MLD / 2)                           median mixed-layer light, mol m-2 h-1
    mu        = 2 [Chl:C_sat / (0.022 + (0.045 - 0.022) exp(-3 Ig))] (1 - exp(-3 Ig))   (Eq. 4)
    NPP       = C mu Zeu h(I0)                                   (Eq. 5)
    Zeu       = ln(0.01) / -k490
    h(I0)     = 0.66125 I0 / (I0 + 4.1)                          (the VGPM light function)

Chl:C_sat = Chl / C from the satellite. mu_max = 2 divisions d-1 (Banse 1991).

Choices made here:
  * I0 for Ig is daily PAR divided by day length (the paper gives I0 in mol m-2 h-1);
    h(I0) uses daily PAR in mol m-2 d-1, as in the VGPM it is borrowed from. The paper uses
    the same symbol for both, so this reading is an interpretation.
  * The paper does not cap mu; `mu_cap` (default None) can impose one.
  * bbp at 443 nm is used for the paper's 440 nm.
Units: Chl mg m-3, bbp m-1, PAR mol photons m-2 d-1, k490 m-1, MLD m. Returns mg C m-2 d-1.
"""
import numpy as np

from ..astronomy.solar import daylength_hours


def carbon(bbp):
    return 13000.0 * (np.asarray(bbp, float) - 0.00035)


def chl_c_max(Ig):
    return 0.022 + (0.045 - 0.022) * np.exp(-3 * np.asarray(Ig, float))


def growth_rate(chl, C, Ig, mu_cap=None):
    mu = 2.0 * (chl / C) / chl_c_max(Ig) * (1 - np.exp(-3 * Ig))
    return mu if mu_cap is None else np.minimum(mu, mu_cap)


def cbpm05(chl, bbp, PAR, k490, mld, lat, yd, mu_cap=None, full_output=False):
    DL = daylength_hours(lat, yd)
    if PAR <= 0 or DL <= 0:
        return dict(NPP=0.0) if full_output else 0.0
    C = float(carbon(bbp))
    if C <= 0:
        return dict(NPP=np.nan) if full_output else np.nan
    I0 = PAR / DL
    Ig = I0 * np.exp(-k490 * mld / 2)
    mu = float(growth_rate(chl, C, Ig, mu_cap))
    zeu = -np.log(0.01) / k490
    h = 0.66125 * PAR / (PAR + 4.1)
    NPP = C * mu * zeu * h
    if not full_output:
        return float(NPP)
    return dict(NPP=float(NPP), C=C, chl_c=chl / C, chl_c_max=float(chl_c_max(Ig)), Ig=Ig,
                mu=mu, zeu=zeu, h=h, DL=DL)
