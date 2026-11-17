"""
Morel (1991) spectral light-photosynthesis model, in the form adapted for satellite use by
Antoine & Morel (1996, Global Biogeochem. Cycles 10, 43-55) and used by Smyth et al. (2005).

    P(z,t)  = 12 Chl(z) a*max phi_mu_max KPUR(T) f(x),   x = PUR(z,t) / KPUR(T)
    PUR     = integral_400^700 [a*(l) / a*max] E0(l,z,t) dl        (absorption-weighted PAR)
    KPUR(T) = KPUR(20) 1.065^(T - 20),  KPUR(20) = 80 umol quanta m-2 s-1
    f(x)    = 1 - exp(-x)       (the "standard" light-saturation curve; no photoinhibition)

In the light-limited limit P = 12 phi_mu_max Chl integral a* E0 dl: quantum yield times absorbed
light, the same core as CAFE, AbPM and WRM. a*max phi_mu_max KPUR is the saturated P^B_max,
so temperature enters only through the saturation irradiance (Eppley-type 1.065 per degree,
about 1.88 per 10 degrees).

phi_mu_max = 0.06 mol C (mol quanta)-1 and KPUR(20) = 80 umol m-2 s-1 follow Antoine & Morel
(1996) and Smyth et al. (2005).

Substitutions (documented in the notebook):
  * a*(l): `astar="fixed"` (default) uses one mean spectrum, the Bricaud et al. (1998) shape
    at Chl = 1 mg m-3 (a*max = 0.038 m2 mg-1 at 440 nm), in the spirit of the mean a*(l) of
    Morel (1991). `astar="chl"` makes it Chl-dependent (Bricaud 1998). Because P^B_max =
    a*max phi_mu_max KPUR, the Chl-dependent option raises P^B_max with a*max: at Chl = 0.07
    and 26 C it reaches ~30 mg C (mg Chl)-1 h-1, several times observed values.
  * Kd(l): Lee et al. (2005) from Case-1 IOPs (models.case1.iops). Morel (1991) used the
    Morel (1988) Kw + chi Chl^e table, which is not reproduced here.
  * Scalar irradiance E0 = Ed / mu with mu = 0.8 by default.
  * Chl(z): uniform, or any array/callable (Morel & Berthon 1989 profiles are not built in).
Units: PAR mol photons m-2 d-1, Chl mg m-3, T deg C. Returns NPP in mg C m-2 d-1.
"""
import numpy as np

from ..astronomy.solar import daylength_hours, solar_cosine
from ..light.spectra import par_spectrum
from ..light.underwater import refracted_mu
from ..optics import case1
from ..optics.case1 import WAVELENGTHS
from ..optics.phytoplankton import bricaud_astar

PHI_MU_MAX = 0.06       # mol C (mol quanta)-1
KPUR20_UMOL = 80.0      # umol quanta m-2 s-1
THETA_T = 1.065         # per degree C


def kpur(sst, kpur20=KPUR20_UMOL):
    """KPUR [mol quanta m-2 h-1] at temperature sst."""
    return kpur20 * THETA_T ** (np.asarray(sst, float) - 20.0) * 3600e-6


def morel91(PAR, chl, lat, yd, sst, chl_profile=None, phi_mu_max=PHI_MU_MAX, kpur20=KPUR20_UMOL,
            mu=0.8, astar="fixed", nt=24, dz=0.5, zmax=None, wavelengths=WAVELENGTHS, full_output=False):
    """Daily NPP [mg C m-2 d-1]. `chl_profile`: None (uniform), array on the depth grid, or a
    callable chl(z). Integration stops at the 0.1 % noon PAR depth unless zmax is given."""
    DL = daylength_hours(lat, yd)
    if PAR <= 0 or DL <= 0:
        return dict(NPP=0.0) if full_output else 0.0
    wl = np.asarray(wavelengths, float)
    zmax = 300.0 if zmax is None else zmax
    z = np.arange(0, zmax + dz / 2, dz)
    if chl_profile is None:
        cz = np.full(z.shape, float(chl))
    elif callable(chl_profile):
        cz = np.asarray(chl_profile(z), float)
    else:
        cz = np.asarray(chl_profile, float)

    frac = (np.arange(nt) + 0.5) / nt
    dt = DL / nt
    Ed0 = np.pi / 2 * PAR / DL * np.sin(np.pi * frac)               # mol m-2 h-1 (sinusoid)
    cosw = refracted_mu(solar_cosine(lat, yd, frac))    # (t,)

    if astar == "fixed":
        astar_ = np.broadcast_to(bricaud_astar(1.0, wl), (z.size, wl.size))
    elif astar == "chl":
        astar_ = bricaud_astar(cz, wl)                         # (z, l)
    else:
        raise ValueError(astar)
    amax = astar_.max(axis=1)                                          # (z,)
    S = par_spectrum(wl)
    # layer-by-layer propagation, Kd depends on Chl(z) and the time of day
    Kd = np.stack([case1.kd(cz, cw, wl, sst) for cw in cosw])  # (t, z, l)
    tau = np.concatenate([np.zeros(Kd.shape[:1] + (1,) + Kd.shape[2:]),
                          np.cumsum(0.5 * (Kd[:, 1:] + Kd[:, :-1]) * dz, axis=1)], axis=1)
    Ed = Ed0[:, None, None] * S * np.exp(-tau)                        # (t, z, l)
    E0 = Ed / mu
    PUR = np.trapezoid(E0 * (astar_ / amax[:, None]), wl, axis=2)      # (t, z) mol m-2 h-1
    PARz = np.trapezoid(Ed, wl, axis=2)
    K = kpur(sst, kpur20)
    x = PUR / K
    P = 12.0 * cz * amax * phi_mu_max * K * (1 - np.exp(-x))         # g C m-3 h-1
    pp_z = P.sum(axis=0) * dt * 1000.0                                # mg C m-3 d-1
    # limit to the 0.1 % noon PAR depth
    noon = PARz[nt // 2] / PARz[nt // 2, 0]
    keep = z <= (z[np.argmax(noon < 1e-3)] if np.any(noon < 1e-3) else z[-1])
    NPP = float(np.trapezoid(pp_z[keep], z[keep]))
    if not full_output:
        return NPP
    return dict(NPP=NPP, z=z[keep], pp_z=pp_z[keep], chl_z=cz[keep], PUR=PUR[:, keep],
                PAR_z=PARz[:, keep], KPUR=K, astar=astar_[0], amax=amax[0], DL=DL,
                pbmax=12000.0 * amax[0] * phi_mu_max * K)
