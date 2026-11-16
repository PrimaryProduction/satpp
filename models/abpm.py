"""
AbPM: absorption-based primary production model (Lee et al. 1996, 2011), as described in
Wu, Lee, Goes, Gomes & Wei (2024), Remote Sens. Environ. 302, 113983,
doi:10.1016/j.rse.2023.113983, with the implementation details they defer to
Zoffoli, Lee & Marra (2018), Front. Mar. Sci. 5:446, doi:10.3389/fmars.2018.00446.

    NPP     = 12000 * integral_0^Zeu  phi(z) * Eabs(z) dz                    [mg C m-2 d-1]
    Eabs(z) = integral_400^700 aph(l) Eday(z,l) dl                           [mol photons m-3 d-1]
    Eday(z,l) = Eday(0-,l) exp(-Kd(l) z)                                    (Wu Eq. 5)
    phi(z)  = phi_m * K_phi / (K_phi + PARday(z)) * exp(-nu * PARday(z))     (Wu Eq. 6)

with phi_m = 0.06 mol C (mol photons)-1, K_phi = 10 mol photons m-2 d-1 and nu = 0.01
(m2 d mol-1; the paper lists mol photons m-2 d-1) kept constant (Wu et al. 2024).
Unlike CAFE and PSM there is no time of day: light and quantum yield are daily quantities
(Kiefer & Mitchell 1983), irradiance is downwelling (no scalar conversion), and aph is
constant with depth.

Choices this module makes where the papers do not give the detail:
  * aph(l) from aph(443) with the Lee et al. (1998, Table 2) model on aph(440); aph(440) is
    solved from aph(443). The model can go negative in the red for small aph; values are
    clipped at zero.
  * Eday(0-,l) = PAR * normalised spectrum. Zoffoli et al. use a HydroLight spectrum (their
    Table A1, 2 nm); here the ASTM G173 PAR spectrum from cafe.py, renormalised. No
    surface loss is applied (none is described); `surface_loss` sets one.
  * Kd(l) from total a and bb with Lee et al. (2005) at the mean daylight solar zenith
    angle (Zoffoli et al.: "average daily zenith angle"). `kd_model="lee2013"` uses the
    Lee et al. (2013) form with the bb ratio term (coefficients as commonly cited:
    m1 = 4.259, gamma = 0.265; check against the paper before relying on it).
  * a = aw + aph + adg(443) exp(-S (l - 443)), S = 0.015 nm-1 (QAA default);
    bb = bbw (Zhang et al. 2009, via cafe.py) + bbp(443) (443/l)^eta.
  * Zeu = depth of 1 % of surface PARday (`zeu_frac=0.005` for the 0.5 % Wu et al. 2021 suggest).
"""
import numpy as np

from . import cafe
from . import scatter

WAVELENGTHS = np.arange(400, 701, 5.0)
PHI_M, K_PHI, NU = 0.06, 10.0, 0.01

# Lee et al. (1998), Table 2: aph(l) = [a0(l) + a1(l) ln(aph(440))] aph(440)
LEE_WL = np.arange(390, 721, 10.0)
LEE_A0 = np.array([0.5813, 0.6843, 0.7782, 0.8637, 0.9603, 1.0, 0.9634, 0.9311, 0.8697, 0.789,
                   0.7558, 0.7333, 0.6911, 0.6327, 0.5681, 0.5046, 0.4262, 0.3433, 0.295, 0.2784,
                   0.2595, 0.2389, 0.2745, 0.3197, 0.3421, 0.3331, 0.3502, 0.561, 0.8435, 0.7485,
                   0.389, 0.136, 0.0545, 0.025])
LEE_A1 = np.array([0.0235, 0.0205, 0.0129, 0.006, 0.002, 0.0, 0.006, 0.0109, 0.0157, 0.0152,
                   0.0256, 0.0559, 0.0865, 0.0981, 0.0969, 0.09, 0.0781, 0.0659, 0.06, 0.0581,
                   0.054, 0.0495, 0.0578, 0.0674, 0.0718, 0.0685, 0.0713, 0.1128, 0.1595, 0.1388,
                   0.0812, 0.0317, 0.0128, 0.005])


def aph440_from_aph443(aph443):
    """Solve aph443 = [a0(443) + a1(443) ln P] P for P = aph(440) (fixed-point iteration)."""
    a0, a1 = np.interp(443, LEE_WL, LEE_A0), np.interp(443, LEE_WL, LEE_A1)
    P = aph443
    for _ in range(50):
        P = aph443 / (a0 + a1 * np.log(P))
    return P


def aph_spectrum(aph443, wavelengths=WAVELENGTHS):
    """Lee et al. (1998) phytoplankton absorption spectrum [m-1] from aph(443), clipped at 0."""
    P = aph440_from_aph443(aph443)
    a0 = np.interp(wavelengths, LEE_WL, LEE_A0)
    a1 = np.interp(wavelengths, LEE_WL, LEE_A1)
    return np.maximum((a0 + a1 * np.log(P)) * P, 0.0)


def surface_spectrum(wavelengths=WAVELENGTHS):
    """Normalised PAR spectrum [nm-1] (integrates to 1 over the grid, trapezoid rule)."""
    s = np.interp(wavelengths, cafe.WAVELENGTHS, cafe.PAR_SPECTRUM)
    return s / np.trapezoid(s, wavelengths)


def mean_daylight_zenith_deg(lat, yd, n=200):
    """Mean solar zenith angle over daylight hours [deg] (CAFE declination formula)."""
    decl = cafe.declination_rad(yd)
    phi = np.deg2rad(lat)
    x = np.clip(-np.tan(phi) * np.tan(decl), -1, 1)
    h0 = np.arccos(x)                                  # half-day hour angle
    if h0 <= 0:
        return 90.0
    h = np.linspace(-h0, h0, n)
    cosz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(h)
    return float(np.rad2deg(np.arccos(np.clip(cosz, -1, 1))).mean())


def kd(a, bb, bbw, zenith_deg, model="lee2005"):
    if model == "lee2005":
        return cafe.kd_lee2005(a, bb, zenith_deg)
    if model == "lee2013":
        return ((1 + 0.005 * zenith_deg) * a
                + (1 - 0.265 * bbw / bb) * 4.259 * (1 - 0.52 * np.exp(-10.8 * a)) * bb)
    raise ValueError(model)


def quantum_yield(par_day, phi_m=PHI_M, K_phi=K_PHI, nu=NU):
    """phi [mol C (mol photons)-1] from daily PAR [mol photons m-2 d-1] (Wu et al. 2024, Eq. 6)."""
    return phi_m * K_phi / (K_phi + par_day) * np.exp(-nu * par_day)


def abpm(PAR, aph_443, adg_443, bbp_443, bbp_s, lat, yd, sst=20.0,
         phi_m=PHI_M, K_phi=K_PHI, nu=NU, s_dg=0.015, zeu_frac=0.01, kd_model="lee2005",
         surface_loss=0.0, dz=0.5, zmax=400.0, wavelengths=WAVELENGTHS, full_output=False):
    """Daily NPP [mg C m-2 d-1] from the absorption-based model.

    PAR in mol photons m-2 d-1; IOPs in m-1 at 443 nm; bbp_s the backscatter spectral slope.
    """
    if PAR <= 0:
        return dict(NPP=0.0) if full_output else 0.0
    if not aph_443 > 0:
        return dict(NPP=np.nan) if full_output else np.nan
    wl = np.asarray(wavelengths, float)
    aw = scatter.calc_aw(wl)
    aph = aph_spectrum(aph_443, wl)
    adg = adg_443 * np.exp(-s_dg * (wl - 443))
    bbw = cafe.betasw_ZHH2009(wl, 35.0, sst) / 2
    bb = bbw + bbp_443 * (443 / wl) ** bbp_s
    a = aw + aph + adg
    zen = mean_daylight_zenith_deg(lat, yd)
    Kd = kd(a, bb, bbw, zen, kd_model)

    z = np.arange(0, zmax + dz / 2, dz)
    E0 = PAR * (1 - surface_loss) * surface_spectrum(wl)          # mol photons m-2 d-1 nm-1
    Eday = E0 * np.exp(-np.outer(z, Kd))                           # (z, l)
    par_z = np.trapezoid(Eday, wl, axis=1)
    eabs = np.trapezoid(aph * Eday, wl, axis=1)                    # mol photons m-3 d-1
    phi = quantum_yield(par_z, phi_m, K_phi, nu)
    npp_z = 12000.0 * phi * eabs                                  # mg C m-3 d-1

    below = np.nonzero(par_z < zeu_frac * par_z[0])[0]
    if below.size == 0:
        zeu = z[-1]
    else:                                                          # interpolate in log space
        j = below[0]
        f = np.log(par_z[j - 1] / (zeu_frac * par_z[0])) / np.log(par_z[j - 1] / par_z[j])
        zeu = z[j - 1] + f * dz
    m = z <= zeu
    zz = np.append(z[m], zeu)
    NPP = np.trapezoid(np.append(npp_z[m], np.interp(zeu, z, npp_z)), zz)
    if not full_output:
        return float(NPP)
    return dict(NPP=float(NPP), z=z, npp_z=npp_z, phi=phi, eabs=eabs, par_z=par_z, zeu=zeu,
                Kd=Kd, aph=aph, a=a, bb=bb, adg=adg, aw=aw, zenith=zen, wavelengths=wl)
