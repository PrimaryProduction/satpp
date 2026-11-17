"""
Diurnal (hourly) absorption-based model for the Geostationary Ocean Color Imager:
Wu, Goes, Gomes, Lee, Noh, Wei, Shang, Salisbury, Mannino, Kim, Park, Ondrusek, Lance,
Wang & Frouin (2022), "Estimates of diurnal and daily net primary productivity using the
Geostationary Ocean Color Imager (GOCI) data", Remote Sens. Environ. 280, 113183,
doi:10.1016/j.rse.2022.113183. (The catalogue entry cites this as a JGR paper; it is RSE.)

For every GOCI hour t (8 slots, about 09:16-16:16 KST):

    NPP_t(z)   = 12000 * 1.2 * phi_t(z) * integral_400^700 aph_t(l) E_t(z,l) dl   [mg C m-3 h-1]
    E_t(z,l)   = PAR_t * S(l) * exp(-Kd_t(l) z)                                  (Eq. 3)
    phi_t(z)   = phi_m * K_phi / (K_phi + PAR_t(z))                              (Eq. 8, Kiefer & Mitchell)
    IPP_t      = integral_0^Zeu NPP_t(z) dz, 1 m steps                           [mg C m-2 h-1]
    daily NPP  = time integral of IPP_t from sunrise (j = 0, IPP = 0) through the GOCI slots
                 (j = 1..8) to sunset (j = 9, IPP = 0)

The factor 1.2 converts planar to scalar irradiance (stated in the paper). phi_m and K_phi
are set per optical-biogeochemical (O-BGC) biome from KORUS-OC (May-June 2016) P-E data
(Table 1, below). There is no photoinhibition term and no time-of-day term in the
parameters: the diurnal signal comes from PAR_t and from aph_t, which GOCI retrieves hourly.

    biome  K_phi (mol photons m-2 h-1)  phi_m (mol C mol photons-1)   where
      1         0.511                       0.012                  northern East Sea / N Yellow Sea
      2         0.408                       0.029                  oligotrophic East Sea
      3         0.639                       0.037                  central Yellow Sea (a)
      4         0.417                       0.042                  central Yellow Sea (b)
      5         0.383                       0.074                  coastal waters around Korea

Gaps and choices (the published equations did not survive text extraction cleanly; check
the version of record before relying on details):
  * Table 1 gives biome 5 phi_m = 0.074, but the Results text says biome-5 values ranged
    0.10-0.125. Table 1 is used.
  * aph(l) shape: the paper uses HOPE (Lee et al. 1999) on GIOP aph(443). Here the Lee et al.
    (1998) shape from abpm.py, as in the daily AbPM.
  * Kd: Lee et al. (2005) from a and bb, evaluated at each hour's solar zenith angle.
  * Zeu: the paper takes it from QAA a and bb (Lee et al. 2007) without stating the light
    level; here the depth of 1 % of that hour's PAR.
  * Sunrise/sunset: the paper fits a curve to j = 0..9 and integrates; the fit is not
    named. Default here is a shape-preserving PCHIP through the ten points; `time_int="trapz"`
    uses straight lines.
  * phi is evaluated with PAR_t(z) at depth (phi_t(z) in the paper); `phi_light="surface"`
    uses PAR_t(0-).
Units: PAR_t in mol photons m-2 h-1 (instantaneous rate); IOPs in m-1 at 443 nm.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

from . import abpm, cafe, common, scatter

WAVELENGTHS = np.arange(400, 701, 5.0)
SCALAR = 1.2
BIOMES = {1: (0.012, 0.511), 2: (0.029, 0.408), 3: (0.037, 0.639),
          4: (0.042, 0.417), 5: (0.074, 0.383)}          # (phi_m, K_phi)
# GOCI-I slots in local solar time at 127 E (KST is UTC+9, i.e. the 135 E meridian):
# 09:16 KST at 127 E is about 08:44 solar time.
GOCI_HOURS = np.arange(8) + 8.73
GOCI2_HOURS = np.arange(10) + 7.73                      # GOCI-II local area: 10 daytime slots


def sun_times(lat, yd):
    """Sunrise and sunset in local solar hours."""
    half = common.daylength_hours(lat, yd) / 2
    return 12.0 - half, 12.0 + half


def solar_zenith_deg(lat, yd, hour):
    """Solar zenith angle [deg] at local solar `hour` (CAFE declination formula)."""
    decl = cafe.declination_rad(yd)
    phi = np.deg2rad(lat)
    h = np.deg2rad(15.0 * (np.asarray(hour, float) - 12.0))
    cosz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(h)
    return np.rad2deg(np.arccos(np.clip(cosz, -1, 1)))


def diurnal_par(PAR_day, lat, yd, hours):
    """Instantaneous PAR [mol photons m-2 h-1] at `hours` for a clear-sky-shaped day.

    The shape is cos(zenith) between sunrise and sunset, scaled so that it integrates to
    PAR_day [mol photons m-2 d-1]. Real GOCI PAR (Frouin & McPherson 2012; Hwang et al. 2022)
    carries the cloud signal hour by hour; use it when available.
    """
    rise, sets = sun_times(lat, yd)
    tt = np.linspace(rise, sets, 721)
    shape = np.cos(np.deg2rad(solar_zenith_deg(lat, yd, tt)))
    norm = np.trapezoid(np.clip(shape, 0, None), tt)
    h = np.asarray(hours, float)
    s = np.where((h > rise) & (h < sets), np.cos(np.deg2rad(solar_zenith_deg(lat, yd, h))), 0.0)
    return PAR_day * np.clip(s, 0, None) / norm


def hourly_ipp(PAR_t, aph_443, adg_443, bbp_443, bbp_s, zenith_deg, biome=5,
               phi_m=None, K_phi=None, sst=20.0, s_dg=0.015, zeu_frac=0.01, dz=1.0,
               zmax=300.0, phi_light="depth", wavelengths=WAVELENGTHS, full_output=False):
    """Euphotic-column NPP rate [mg C m-2 h-1] for one GOCI hour."""
    pm, kp = BIOMES[biome]
    pm = pm if phi_m is None else phi_m
    kp = kp if K_phi is None else K_phi
    if PAR_t <= 0:
        return dict(IPP=0.0, zeu=np.nan) if full_output else 0.0
    wl = np.asarray(wavelengths, float)
    aw = scatter.calc_aw(wl)
    aph = abpm.aph_spectrum(aph_443, wl)
    adg = adg_443 * np.exp(-s_dg * (wl - 443))
    bbw = cafe.betasw_ZHH2009(wl, 35.0, sst) / 2
    bb = bbw + bbp_443 * (443 / wl) ** bbp_s
    a = aw + aph + adg
    Kd = cafe.kd_lee2005(a, bb, zenith_deg)

    z = np.arange(0, zmax + dz / 2, dz)
    E = PAR_t * abpm.surface_spectrum(wl) * np.exp(-np.outer(z, Kd))   # mol m-2 h-1 nm-1
    par_z = np.trapezoid(E, wl, axis=1)
    eabs = SCALAR * np.trapezoid(aph * E, wl, axis=1)                    # mol photons m-3 h-1
    light = par_z if phi_light == "depth" else np.full_like(par_z, par_z[0])
    phi = pm * kp / (kp + light)
    npp_z = 12000.0 * phi * eabs                                         # mg C m-3 h-1

    below = np.nonzero(par_z < zeu_frac * par_z[0])[0]
    zeu = z[-1] if below.size == 0 else z[below[0] - 1] + dz * (
        np.log(par_z[below[0] - 1] / (zeu_frac * par_z[0])) / np.log(par_z[below[0] - 1] / par_z[below[0]]))
    m = z <= zeu
    ipp = np.trapezoid(np.append(npp_z[m], np.interp(zeu, z, npp_z)), np.append(z[m], zeu))
    if not full_output:
        return float(ipp)
    return dict(IPP=float(ipp), z=z, npp_z=npp_z, phi=phi, par_z=par_z, eabs=eabs, zeu=float(zeu), Kd=Kd)


def goci_abpm(PAR_t, aph_443, adg_443, bbp_443, bbp_s, lat, yd, hours=GOCI_HOURS, biome=5,
              phi_m=None, K_phi=None, sst=20.0, time_int="pchip", phi_light="depth",
              full_output=False, **kw):
    """Daily NPP [mg C m-2 d-1] from hourly geostationary observations.

    PAR_t, aph_443, adg_443, bbp_443 may be scalars or arrays with one value per slot in
    `hours` (local solar time); a scalar is held constant through the day. NaN slots
    (cloud) are dropped, as in the paper, and the day is integrated over the slots left.
    """
    hours = np.asarray(hours, float)
    n = hours.size
    bc = lambda x: np.broadcast_to(np.asarray(x, float), (n,))
    P, A, D, B = bc(PAR_t), bc(aph_443), bc(adg_443), bc(bbp_443)
    rise, sets = sun_times(lat, yd)
    ok = (hours > rise) & (hours < sets) & np.isfinite(P) & np.isfinite(A) & np.isfinite(D) & np.isfinite(B)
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
                sunrise=rise, sunset=sets, phi_m=BIOMES[biome][0] if phi_m is None else phi_m,
                K_phi=BIOMES[biome][1] if K_phi is None else K_phi)
