"""AbPM absorption-based primary production model (Wu et al. 2024).

AbPM: absorption-based primary production model (Lee et al. 1996, 2011), as described in
Wu, Lee, Goes, Gomes & Wei (2024), Remote Sens. Environ. 302, 113983,
doi:10.1016/j.rse.2023.113983, with the implementation details they defer to
Zoffoli, Lee & Marra (2018), Front. Mar. Sci. 5:446, doi:10.3389/fmars.2018.00446.

    NPP     = 12000 * integral_0^Zeu  phi(z) * Eabs(z) dz                 [mg C m-2 d-1]
    Eabs(z) = integral_400^700 aph(l) Eday(z,l) dl                 [mol photons m-3 d-1]
    Eday(z,l) = Eday(0-,l) exp(-Kd(l) z)                                    (Wu Eq. 5)
    phi(z)  = phi_m * K_phi / (K_phi + PARday(z)) * exp(-nu * PARday(z))     (Wu Eq. 6)

with phi_m = 0.06 mol C (mol photons)-1, K_phi = 10 mol photons m-2 d-1 and nu = 0.01
(m2 d mol-1; the paper lists mol photons m-2 d-1) kept constant (Wu et al. 2024).
Unlike CAFE and PSM there is no time of day: light and quantum yield are daily
quantities (Kiefer & Mitchell 1983), irradiance is downwelling (no scalar conversion),
and aph is constant with depth.

Choices this module makes where the papers do not give the detail:
  * aph(l) from aph(443) with the Lee et al. (1998, Table 2) model on aph(440); aph(440)
    is solved from aph(443). The model can go negative in the red for small aph; values
    are clipped at zero.
  * Eday(0-,l) = PAR * normalised spectrum. Zoffoli et al. use a HydroLight spectrum
    (their Table A1, 2 nm); here the ASTM G173 PAR spectrum from pp_models.optics,
    renormalised. No surface loss is applied (none is described); `surface_loss` sets
    one.
  * Kd(l) from total a and bb with Lee et al. (2005) at the mean daylight solar zenith
    angle (Zoffoli et al.: "average daily zenith angle"). `kd_model="lee2013"` uses the
    Lee et al. (2013) form with the bb ratio term (coefficients as commonly cited:
    m1 = 4.259, gamma = 0.265; check against the paper before relying on it).
  * a = aw + aph + adg(443) exp(-S (l - 443)), S = 0.015 nm-1 (QAA default);
    bb = bbw (Zhang et al. 2009, via pp_models.optics) + bbp(443) (443/l)^eta.
  * Zeu = depth of 1 % of surface PARday (`zeu_frac=0.005` for the 0.5 % Wu et al. 2021
    suggest).
"""
import numpy as np

from ..astronomy.solar import mean_daylight_zenith_deg
from ..light.spectra import par_spectrum
from ..optics import water
from ..optics.attenuation import kd_lee2005, kd_lee2013
from ..optics.cdom import adg_spectrum
from ..optics.phytoplankton import (  # noqa: F401
    aph440_from_aph443,
    aph_spectrum_lee1998,
)
from ..optics.water import betasw_ZHH2009
from ..physiology.quantum_yield import kiefer_mitchell

WAVELENGTHS = np.arange(400, 701, 5.0)
PHI_M, K_PHI, NU = 0.06, 10.0, 0.01



def kd(a, bb, bbw, zenith_deg, model="lee2005"):
    """Diffuse attenuation with the AbPM choice of formula.

    Parameters
    ----------
    a : array_like
        Total absorption [m-1].
    bb : array_like
        Total backscattering [m-1].
    bbw : array_like
        Backscattering by water [m-1] (used by Lee et al. 2013).
    zenith_deg : float
        Solar zenith angle [degrees].
    model : {'lee2005', 'lee2013'}, optional
        Formula. Default 'lee2005'.

    Returns
    -------
    ndarray
        Kd [m-1].
    """
    if model == "lee2005":
        return kd_lee2005(a, bb, zenith_deg)
    if model == "lee2013":
        return kd_lee2013(a, bb, bbw, zenith_deg)
    raise ValueError(model)


def quantum_yield(par_day, phi_m=PHI_M, K_phi=K_PHI, nu=NU):
    """Quantum yield from daily PAR (Wu et al. 2024, Eq. 6).

    Parameters
    ----------
    par_day : float or array_like
        Daily PAR at depth [mol photons m-2 d-1].
    phi_m : float, optional
        Maximum quantum yield [mol C (mol photons)-1]. Default 0.06.
    K_phi : float, optional
        Half-saturation PAR [mol photons m-2 d-1]. Default 10.
    nu : float, optional
        Photoinhibition coefficient [(mol photons m-2 d-1)-1]. Default 0.01.

    Returns
    -------
    float or ndarray
        Quantum yield [mol C (mol photons)-1].
    """
    return kiefer_mitchell(par_day, phi_m, K_phi, nu)


def abpm(PAR, aph_443, adg_443, bbp_443, bbp_s, lat, yd, sst=20.0,
         phi_m=PHI_M, K_phi=K_PHI, nu=NU, s_dg=0.015, zeu_frac=0.01, kd_model="lee2005",
         surface_loss=0.0, dz=0.5, zmax=400.0, wavelengths=WAVELENGTHS,
         full_output=False):
    """Daily NPP from the absorption-based model.

    ``NPP(z) = 12000 phi(z) int aph(l) E(z, l) dl``, with E the daily spectral light
    and phi a Kiefer & Mitchell yield with photoinhibition, integrated to the
    euphotic depth.

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    aph_443 : float
        Phytoplankton absorption at 443 nm [m-1].
    adg_443 : float
        CDOM + detritus absorption at 443 nm [m-1].
    bbp_443 : float
        Particulate backscattering at 443 nm [m-1].
    bbp_s : float
        Spectral slope of particulate backscattering.
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    sst : float, optional
        Temperature for seawater scattering [degrees C]. Default 20.
    phi_m : float, optional
        Maximum quantum yield [mol C (mol photons)-1]. Default 0.06.
    K_phi : float, optional
        Half-saturation PAR [mol photons m-2 d-1]. Default 10.
    nu : float, optional
        Photoinhibition coefficient [(mol photons m-2 d-1)-1]. Default 0.01.
    s_dg : float, optional
        Spectral slope of adg [nm-1]. Default 0.015.
    zeu_frac : float, optional
        Light level that defines the euphotic depth. Default 0.01.
    kd_model : {'lee2005', 'lee2013'}, optional
        Kd formula. Default 'lee2005'.
    surface_loss : float, optional
        Fraction of PAR lost at the surface. Default 0.
    dz : float, optional
        Depth step [m]. Default 0.5.
    zmax : float, optional
        Deepest depth computed [m]. Default 400.
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 400-700 nm at 5 nm.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP`` and the IOPs,
        ``Kd``, the light and yield profiles ``par_z``, ``eabs``, ``phi``, ``npp_z`` on
        ``z``, ``zenith`` and ``zeu``.
    """
    if PAR <= 0:
        return dict(NPP=0.0) if full_output else 0.0
    if not aph_443 > 0:
        return dict(NPP=np.nan) if full_output else np.nan
    wl = np.asarray(wavelengths, float)
    aw = water.calc_aw(wl)
    aph = aph_spectrum_lee1998(aph_443, wl)
    adg = adg_spectrum(adg_443, wl, s_dg)
    bbw = betasw_ZHH2009(wl, 35.0, sst) / 2
    bb = bbw + bbp_443 * (443 / wl) ** bbp_s
    a = aw + aph + adg
    zen = mean_daylight_zenith_deg(lat, yd)
    Kd = kd(a, bb, bbw, zen, kd_model)

    z = np.arange(0, zmax + dz / 2, dz)
    E0 = PAR * (1 - surface_loss) * par_spectrum(wl)          # mol photons m-2 d-1 nm-1
    Eday = E0 * np.exp(-np.outer(z, Kd))                           # (z, l)
    par_z = np.trapezoid(Eday, wl, axis=1)
    eabs = np.trapezoid(aph * Eday, wl, axis=1)                    # mol photons m-3 d-1
    phi = quantum_yield(par_z, phi_m, K_phi, nu)
    npp_z = 12000.0 * phi * eabs                                  # mg C m-3 d-1

    below = np.nonzero(par_z < zeu_frac * par_z[0])[0]
    if below.size == 0:
        zeu = z[-1]
    # interpolate in log space
    else:
        j = below[0]
        f = (np.log(par_z[j - 1] / (zeu_frac * par_z[0]))
             / np.log(par_z[j - 1] / par_z[j]))
        zeu = z[j - 1] + f * dz
    m = z <= zeu
    zz = np.append(z[m], zeu)
    NPP = np.trapezoid(np.append(npp_z[m], np.interp(zeu, z, npp_z)), zz)
    if not full_output:
        return float(NPP)
    return dict(NPP=float(NPP), z=z, npp_z=npp_z, phi=phi, eabs=eabs, par_z=par_z,
                zeu=zeu, Kd=Kd, aph=aph, a=a, bb=bb, adg=adg, aw=aw, zenith=zen,
                wavelengths=wl)
