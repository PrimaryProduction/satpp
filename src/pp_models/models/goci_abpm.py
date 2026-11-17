"""GOCI hourly absorption-based primary production model (Wu et al. 2022).

Diurnal (hourly) absorption-based model for the Geostationary Ocean Color Imager:
Wu, Goes, Gomes, Lee, Noh, Wei, Shang, Salisbury, Mannino, Kim, Park, Ondrusek, Lance,
Wang & Frouin (2022), "Estimates of diurnal and daily net primary productivity using the
Geostationary Ocean Color Imager (GOCI) data", Remote Sens. Environ. 280, 113183,
doi:10.1016/j.rse.2022.113183. (The catalogue entry cites this as a JGR paper; it is
RSE.)

For every GOCI hour t (8 slots, about 09:16-16:16 KST):

    NPP_t(z)   = 12000 * 1.2 * phi_t(z) * integral_400^700 aph_t(l) E_t(z,l) dl
                 [mg C m-3 h-1]
    E_t(z,l)   = PAR_t * S(l) * exp(-Kd_t(l) z)                                  (Eq. 3)
    phi_t(z)   = phi_m * K_phi / (K_phi + PAR_t(z))           (Eq. 8, Kiefer & Mitchell)
    IPP_t      = integral_0^Zeu NPP_t(z) dz, 1 m steps                    [mg C m-2 h-1]
    daily NPP  = time integral of IPP_t from sunrise (j = 0, IPP = 0) through the GOCI
    slots
                 (j = 1..8) to sunset (j = 9, IPP = 0)

The factor 1.2 converts planar to scalar irradiance (stated in the paper). phi_m and
K_phi are set per optical-biogeochemical (O-BGC) biome from KORUS-OC (May-June 2016) P-E
data (Table 1, below). There is no photoinhibition term and no time-of-day term in the
parameters: the diurnal signal comes from PAR_t and from aph_t, which GOCI retrieves
hourly.

    biome  K_phi (mol photons m-2 h-1)  phi_m (mol C mol photons-1)   where
      1         0.511                       0.012       northern East Sea / N Yellow Sea
      2         0.408                       0.029                  oligotrophic East Sea
      3         0.639                       0.037                 central Yellow Sea (a)
      4         0.417                       0.042                 central Yellow Sea (b)
      5         0.383                       0.074            coastal waters around Korea

Gaps and choices (the published equations did not survive text extraction cleanly; check
the version of record before relying on details):
  * Table 1 gives biome 5 phi_m = 0.074, but the Results text says biome-5 values ranged
    0.10-0.125. Table 1 is used.
  * aph(l) shape: the paper uses HOPE (Lee et al. 1999) on GIOP aph(443). Here the Lee
    et al.
    (1998) shape (pp_models.optics.phytoplankton), as in the daily AbPM.
  * Kd: Lee et al. (2005) from a and bb, evaluated at each hour's solar zenith angle.
  * Zeu: the paper takes it from QAA a and bb (Lee et al. 2007) without stating the
    light level; here the depth of 1 % of that hour's PAR.
  * Sunrise/sunset: the paper fits a curve to j = 0..9 and integrates; the fit is not
    named. Default here is a shape-preserving PCHIP through the ten points;
    `time_int="trapz"` uses straight lines.
  * phi is evaluated with PAR_t(z) at depth (phi_t(z) in the paper);
    `phi_light="surface"` uses PAR_t(0-).
Units: PAR_t in mol photons m-2 h-1 (instantaneous rate); IOPs in m-1 at 443 nm.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

from ..astronomy.solar import solar_zenith_deg, sun_times
from ..light.diurnal import diurnal_par  # noqa: F401
from ..light.spectra import par_spectrum
from ..optics import water
from ..optics.attenuation import kd_lee2005
from ..optics.cdom import adg_spectrum
from ..optics.phytoplankton import aph_spectrum_lee1998
from ..optics.water import betasw_ZHH2009
from ..physiology.quantum_yield import kiefer_mitchell

WAVELENGTHS = np.arange(400, 701, 5.0)
SCALAR = 1.2
BIOMES = {1: (0.012, 0.511), 2: (0.029, 0.408), 3: (0.037, 0.639),
          4: (0.042, 0.417), 5: (0.074, 0.383)}          # (phi_m, K_phi)
# GOCI-I slots in local solar time at 127 E (KST is UTC+9, i.e. the 135 E meridian):
# 09:16 KST at 127 E is about 08:44 solar time.
GOCI_HOURS = np.arange(8) + 8.73
# GOCI-II local area: 10 daytime slots
GOCI2_HOURS = np.arange(10) + 7.73


def hourly_ipp(PAR_t, aph_443, adg_443, bbp_443, bbp_s, zenith_deg, biome=5,
               phi_m=None, K_phi=None, sst=20.0, s_dg=0.015, zeu_frac=0.01, dz=1.0,
               zmax=300.0, phi_light="depth", wavelengths=WAVELENGTHS,
               full_output=False):
    """Euphotic-column NPP rate for one GOCI hour.

    Parameters
    ----------
    PAR_t : float
        Instantaneous PAR [mol photons m-2 h-1].
    aph_443 : float
        Phytoplankton absorption at 443 nm [m-1].
    adg_443 : float
        CDOM + detritus absorption at 443 nm [m-1].
    bbp_443 : float
        Particulate backscattering at 443 nm [m-1].
    bbp_s : float
        Spectral slope of particulate backscattering.
    zenith_deg : float
        Solar zenith angle [degrees].
    biome : {1, 2, 3, 4, 5}, optional
        O-BGC biome that sets phi_m and K_phi. Default 5.
    phi_m : float, optional
        Override the biome's maximum quantum yield.
    K_phi : float, optional
        Override the biome's half-saturation PAR [mol photons m-2 h-1].
    sst : float, optional
        Temperature for seawater scattering [degrees C]. Default 20.
    s_dg : float, optional
        Spectral slope of adg [nm-1]. Default 0.015.
    zeu_frac : float, optional
        Light level that defines the euphotic depth. Default 0.01.
    dz : float, optional
        Depth step [m]. Default 1.
    zmax : float, optional
        Deepest depth [m]. Default 300.
    phi_light : {'depth', 'surface'}, optional
        Use PAR at depth (default) or at the surface in the yield.
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 400-700 nm at 5 nm.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the rate.

    Returns
    -------
    float or dict
        Column NPP rate [mg C m-2 h-1]. With `full_output`, a dict with ``IPP``,
        ``z``, ``npp_z``, ``phi``, ``par_z``, ``eabs``, ``zeu`` and ``Kd``.
    """
    pm, kp = BIOMES[biome]
    pm = pm if phi_m is None else phi_m
    kp = kp if K_phi is None else K_phi
    if PAR_t <= 0:
        return dict(IPP=0.0, zeu=np.nan) if full_output else 0.0
    wl = np.asarray(wavelengths, float)
    aw = water.calc_aw(wl)
    aph = aph_spectrum_lee1998(aph_443, wl)
    adg = adg_spectrum(adg_443, wl, s_dg)
    bbw = betasw_ZHH2009(wl, 35.0, sst) / 2
    bb = bbw + bbp_443 * (443 / wl) ** bbp_s
    a = aw + aph + adg
    Kd = kd_lee2005(a, bb, zenith_deg)

    z = np.arange(0, zmax + dz / 2, dz)
    E = PAR_t * par_spectrum(wl) * np.exp(-np.outer(z, Kd))   # mol m-2 h-1 nm-1
    par_z = np.trapezoid(E, wl, axis=1)
    # mol photons m-3 h-1
    eabs = SCALAR * np.trapezoid(aph * E, wl, axis=1)
    light = par_z if phi_light == "depth" else np.full_like(par_z, par_z[0])
    phi = kiefer_mitchell(light, pm, kp)
    npp_z = 12000.0 * phi * eabs                                         # mg C m-3 h-1

    below = np.nonzero(par_z < zeu_frac * par_z[0])[0]
    if below.size == 0:
        zeu = z[-1]
    else:
        j = below[0]
        zeu = z[j - 1] + dz * (np.log(par_z[j - 1] / (zeu_frac * par_z[0]))
                               / np.log(par_z[j - 1] / par_z[j]))
    m = z <= zeu
    ipp = np.trapezoid(np.append(npp_z[m], np.interp(zeu, z, npp_z)),
                       np.append(z[m], zeu))
    if not full_output:
        return float(ipp)
    return dict(IPP=float(ipp), z=z, npp_z=npp_z, phi=phi, par_z=par_z, eabs=eabs,
                zeu=float(zeu), Kd=Kd)


def goci_abpm(PAR_t, aph_443, adg_443, bbp_443, bbp_s, lat, yd, hours=GOCI_HOURS,
              biome=5,
              phi_m=None, K_phi=None, sst=20.0, time_int="pchip", phi_light="depth",
              full_output=False, **kw):
    """Daily NPP from hourly geostationary observations (Wu et al. 2022).

    The inputs may be scalars or arrays with one value per slot in `hours`; a scalar
    is held constant through the day. NaN slots (cloud) are dropped and the day is
    integrated over the remaining slots, from zero at sunrise to zero at sunset.

    Parameters
    ----------
    PAR_t : float or array_like
        Instantaneous PAR [mol photons m-2 h-1] per slot.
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
    hours : array_like, optional
        Local solar time of each slot [h]. Default: the GOCI-I slots.
    biome : {1, 2, 3, 4, 5}, optional
        O-BGC biome. Default 5.
    phi_m, K_phi : float, optional
        Override the biome parameters.
    sst : float, optional
        Temperature for seawater scattering [degrees C]. Default 20.
    time_int : {'pchip', 'trapz'}, optional
        Integration over the day. Default 'pchip'.
    phi_light : {'depth', 'surface'}, optional
        Light used in the yield. Default 'depth'.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.
    **kw
        Passed to `hourly_ipp`.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP`` and ``hours``,
        ``IPP_t``, ``zeu_t``, ``zenith``, ``sunrise``, ``sunset``, ``phi_m`` and
        ``K_phi``.
    """
    hours = np.asarray(hours, float)
    n = hours.size

    def bc(x):
        return np.broadcast_to(np.asarray(x, float), (n,))

    P, A, D, B = bc(PAR_t), bc(aph_443), bc(adg_443), bc(bbp_443)
    rise, sets = sun_times(lat, yd)
    ok = ((hours > rise) & (hours < sets) & np.isfinite(P) & np.isfinite(A)
          & np.isfinite(D) & np.isfinite(B))
    zen = solar_zenith_deg(lat, yd, hours)
    ipp = np.full(n, np.nan)
    zeu = np.full(n, np.nan)
    for i in np.nonzero(ok)[0]:
        o = hourly_ipp(P[i], A[i], D[i], B[i], bbp_s, zen[i], biome, phi_m, K_phi, sst,
                       phi_light=phi_light, full_output=True, **kw)
        ipp[i], zeu[i] = o["IPP"], o["zeu"]
    if not ok.any():
        npp = np.nan
    else:
        tt = np.concatenate([[rise], hours[ok], [sets]])
        yy = np.concatenate([[0.0], ipp[ok], [0.0]])
        if time_int == "trapz":
            npp = np.trapezoid(yy, tt)
        else:
            fine = np.linspace(rise, sets, 721)
            npp = np.trapezoid(np.clip(PchipInterpolator(tt, yy)(fine), 0, None), fine)
    if not full_output:
        return float(npp)
    return dict(NPP=float(npp), hours=hours, IPP_t=ipp, zeu_t=zeu, zenith=zen,
                sunrise=rise, sunset=sets,
                phi_m=BIOMES[biome][0] if phi_m is None else phi_m,
                K_phi=BIOMES[biome][1] if K_phi is None else K_phi)
