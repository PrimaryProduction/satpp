"""
Arrigo et al. (2008) Southern Ocean / Arctic primary production algorithm
(Arrigo, van Dijken & Bushinsky 2008, JGR 113, C08004; Pabi et al. 2008; built on Arrigo et
al. 1998, JGR 103, 15587). Growth-rate (carbon-specific) formulation:

    PP       = integral_0^100 integral_0^24h Chl(z) (C:Chl) G(z,t) dt dz            (Eq. 7)
    G(z,t)   = Gmax(T) L(z,t),   Gmax = G0 exp(r T),  G0 = 0.59 d-1, r = 0.0633 C-1 (Eqs. 8-9)
    L(z,t)   = 1 - exp(-PUR(z,t) / Ek'(z))                                         (Eq. 10)
    PUR      = integral_400^700 Ed(l,z,t) a*(l)/a*max dl                            (Eq. 11)
    Ek'(z)   = Ek'max / (1 + 2 exp(-B PUR*(z))),  B = exp(1.089 - 2.12 log10 Ek'max) (Eqs. 13-14)
    PUR*     = PUR averaged over the photoperiod, and over depth inside the mixed layer (Eq. 12)
    Kd(l)    = (aw + ad + as + a*ph Chl + bbw + bbp) / mu
    ad = 0.006 Chl exp(-0.0143 (l-400)),  as = 0.025 exp(-0.012 (l-400))
    C:Chl = 88.5 g:g,  Ek'max = 80 umol m-2 s-1 (so Ek'min = Ek'max/3 = 26.7, paper: 26.4)
    Chl(z) = Chl(0) in the mixed layer, Chl(0) exp(-0.033 (z - MLD)) below             (Eq. 1)

Notes on the transcription:
  * The paper writes B with "log"; log10 is used here because it reproduces the stated
    Ek'min (= Ek'max/3 at PUR* = 0) and gives realistic acclimation (ln makes B ~ 3e-4, so Ek'
    never leaves its minimum).
  * Eq. 1 as extracted reads exp[0.033 (z - MLD)], which grows with depth; the decaying form
    is used (the paper notes results are insensitive to this choice).
  * G0 is per day; the hourly rate is Gmax/24 L.
Substitutions:
  * a*ph(l): Arrigo et al. (1998b) Ross Sea spectrum is not tabulated here; Bricaud et al.
    (1998) Chl-specific absorption is used instead (it is also a*(l) in the PUR weight).
  * bbp: Morel & Maritorena (2001)-type backscatter (the paper cites Smith & Baker 1981).
  * mu = cosine of the refracted solar zenith angle, hour by hour.
  * Surface irradiance: daily satellite PAR (clouds included) spread over the day as
    cos(zenith), times the ASTM spectral shape; (1 - R) with R = 0 by default.
  * Sea ice: pixels with ice concentration > 10 % return NaN, as the paper excludes them.
Units: PAR mol photons m-2 d-1. Returns NPP in mg C m-2 d-1.
"""
import numpy as np

from . import cafe, common

G0 = 0.59            # d-1
R_T = 0.0633         # C-1
C_CHL = 88.5         # g:g
EKMAX_UMOL = 80.0    # umol m-2 s-1


def gmax(sst):
    """Maximum net growth rate [d-1] (Eppley-type, Eq. 9)."""
    return G0 * np.exp(R_T * np.asarray(sst, float))


def ek_prime(pur_star_umol, ekmax=EKMAX_UMOL):
    """Photoacclimated Ek' [umol m-2 s-1] from the photoperiod-mean PUR* (Eqs. 13-14)."""
    B = np.exp(1.089 - 2.12 * np.log10(ekmax))
    return ekmax / (1 + 2 * np.exp(-B * np.asarray(pur_star_umol, float)))


def chl_profile(chl0, z, mld, decay=0.033):
    return np.where(z <= mld, chl0, chl0 * np.exp(-decay * (z - mld)))


def kd_spectrum(chl, mu, wavelengths=common.WAVELENGTHS, sst=0.0):
    wl = np.asarray(wavelengths, float)
    chl = np.asarray(chl, float)[..., None]
    aw = np.interp(wl, cafe.WAVELENGTHS, cafe.AW)
    ad = 0.006 * chl * np.exp(-0.0143 * (wl - 400))
    as_ = 0.025 * np.exp(-0.012 * (wl - 400))
    aph = chl * common.bricaud_astar(chl[..., 0], wl)
    iop = common.case1_iops(chl[..., 0], wl, sst=sst)
    return (aw + ad + as_ + aph + iop["bbw"] + iop["bbp"]) / mu


def arrigo08(PAR, chl, lat, yd, sst, mld, ice=0.0, ekmax=EKMAX_UMOL, surface_loss=0.0,
             zmax=100.0, dz=1.0, nt=24, wavelengths=common.WAVELENGTHS, full_output=False):
    """Daily NPP [mg C m-2 d-1] on a 1 m, hourly grid to 100 m."""
    if ice > 0.1:
        return dict(NPP=np.nan) if full_output else np.nan
    DL = common.daylength_hours(lat, yd)
    if PAR <= 0 or DL <= 0:
        return dict(NPP=0.0) if full_output else 0.0
    wl = np.asarray(wavelengths, float)
    z = np.arange(0, zmax + dz / 2, dz)
    cz = chl_profile(chl, z, mld)

    frac = (np.arange(nt) + 0.5) / nt
    dt = DL / nt
    cosz = common.solar_cosine(lat, yd, frac)
    w = cosz / (cosz.sum() * dt)                                      # h-1, integrates to 1 per day
    Ed0 = PAR * (1 - surface_loss) * w                                # mol m-2 h-1
    mu = common.refracted_mu(cosz)
    S = common.surface_spectrum(wl)
    astar = common.bricaud_astar(cz, wl)                              # (z, l)
    weight = astar / astar.max(axis=1, keepdims=True)
    Kd = np.stack([kd_spectrum(cz, m, wl, sst) for m in mu])          # (t, z, l)
    tau = np.concatenate([np.zeros((nt, 1, wl.size)),
                          np.cumsum(0.5 * (Kd[:, 1:] + Kd[:, :-1]) * dz, axis=1)], axis=1)
    Ed = Ed0[:, None, None] * S * np.exp(-tau)
    PUR = np.trapezoid(Ed * weight, wl, axis=2)                       # (t, z) mol m-2 h-1
    pur_umol = PUR / 3600e-6

    pur_star = pur_umol.mean(axis=0)                                  # photoperiod mean
    ml = z <= mld
    if ml.any():
        pur_star = np.where(ml, pur_star[ml].mean(), pur_star)
    Ek = ek_prime(pur_star, ekmax)
    L = 1 - np.exp(-pur_umol / Ek)
    G = gmax(sst) / 24.0 * L                                          # h-1
    pp_z = (cz * C_CHL * G).sum(axis=0) * dt                          # mg C m-3 d-1
    NPP = float(np.trapezoid(pp_z, z))
    if not full_output:
        return NPP
    return dict(NPP=NPP, z=z, pp_z=pp_z, chl_z=cz, PUR=PUR, Ek=Ek, pur_star=pur_star,
                gmax=float(gmax(sst)), DL=DL, PAR_z=np.trapezoid(Ed, wl, axis=2))
