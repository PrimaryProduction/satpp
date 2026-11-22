"""Arrigo et al. (2008) polar primary production algorithm.

Arrigo et al. (2008) Southern Ocean / Arctic primary production algorithm (Arrigo, van
Dijken & Bushinsky 2008, JGR 113, C08004; Pabi et al. 2008; built on Arrigo et al. 1998,
JGR 103, 15587). Growth-rate (carbon-specific) formulation:

    PP       = integral_0^100 integral_0^24h Chl(z) (C:Chl) G(z,t) dt dz      (Eq. 7)
    G(z,t)   = Gmax(T) L(z,t),  Gmax = G0 exp(r T)                          (Eqs. 8-9)
               G0 = 0.59 d-1, r = 0.0633 C-1
    L(z,t)   = 1 - exp(-PUR(z,t) / Ek'(z))                                   (Eq. 10)
    PUR      = integral_400^700 Ed(l,z,t) a*(l)/a*max dl                     (Eq. 11)
    Ek'(z)   = Ek'max / (1 + 2 exp(-B PUR*(z)))                            (Eqs. 13-14)
               B = exp(1.089 - 2.12 log10 Ek'max)
    PUR*     = PUR averaged over the photoperiod, and over depth inside the
               mixed layer                                                   (Eq. 12)
    Kd(l)    = (aw + ad + as + a*ph Chl + bbw + bbp) / mu
    ad = 0.006 Chl exp(-0.0143 (l-400)),  as = 0.025 exp(-0.012 (l-400))
    C:Chl = 88.5 g:g,  Ek'max = 80 umol m-2 s-1
            (so Ek'min = Ek'max/3 = 26.7, paper: 26.4)
    Chl(z) = Chl(0) in the mixed layer, Chl(0) exp(-0.033 (z - MLD)) below       (Eq. 1)

Notes on the transcription:
  * The paper writes B with "log"; log10 is used here because it reproduces the stated
    Ek'min (= Ek'max/3 at PUR* = 0) and gives realistic acclimation (ln makes B ~ 3e-4,
    so Ek' never leaves its minimum).
  * Eq. 1 as extracted reads exp[0.033 (z - MLD)], which grows with depth; the decaying
    form is used (the paper notes results are insensitive to this choice).
  * G0 is per day; the hourly rate is Gmax/24 L.
Substitutions:
  * a*ph(l): Arrigo et al. (1998b) Ross Sea spectrum is not tabulated here; Bricaud et
    al.
    (1998) Chl-specific absorption is used instead (it is also a*(l) in the PUR weight).
  * bbp: Morel & Maritorena (2001)-type backscatter (the paper cites Smith & Baker
    1981).
  * mu = cosine of the refracted solar zenith angle, hour by hour.
  * Surface irradiance: daily satellite PAR (clouds included) spread over the day as
    cos(zenith), times the ASTM spectral shape; (1 - R) with R = 0 by default.
  * Sea ice: pixels with ice concentration > 10 % return NaN, as the paper excludes
    them.
Units: PAR mol photons m-2 d-1. Returns NPP in mg C m-2 d-1.
"""
import numpy as np

from ..astronomy.solar import daylength_hours, solar_cosine
from ..light.spectra import par_spectrum
from ..light.underwater import refracted_mu
from ..optics import case1
from ..optics.case1 import WAVELENGTHS
from ..optics.phytoplankton import bricaud_astar
from ..optics.water import aw_10nm
from ..physiology.photoacclimation import EKMAX_UMOL, ek_prime
from ..physiology.temperature import eppley_gmax

C_CHL = 88.5         # g:g


def chl_profile(chl0, z, mld, decay=0.033):
    """Chl uniform in the mixed layer and decaying exponentially below it.

    Parameters
    ----------
    chl0 : float
        Surface Chl [mg m-3].
    z : ndarray
        Depths [m].
    mld : float
        Mixed-layer depth [m].
    decay : float, optional
        Decay rate below the mixed layer [m-1]. Default 0.033.

    Returns
    -------
    ndarray
        Chl [mg m-3] at `z`.
    """
    return np.where(z <= mld, chl0, chl0 * np.exp(-decay * (z - mld)))


def kd_spectrum(chl, mu, wavelengths=WAVELENGTHS, sst=0.0):
    """Spectral Kd from Arrigo's absorption and backscattering terms.

    ``Kd = (aw + a_detritus + a_CDOM + aph + bbw + bbp) / mu``.

    Parameters
    ----------
    chl : ndarray, shape (nz, 1) or (nz,)
        Chl [mg m-3].
    mu : float
        Cosine of the in-water solar zenith angle.
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 400-700 nm at 10 nm.
    sst : float, optional
        Temperature for seawater scattering [degrees C]. Default 0.

    Returns
    -------
    ndarray
        Kd [m-1], shape (nz, nl).
    """
    wl = np.asarray(wavelengths, float)
    chl = np.asarray(chl, float)[..., None]
    aw = aw_10nm(wl)
    ad = 0.006 * chl * np.exp(-0.0143 * (wl - 400))
    as_ = 0.025 * np.exp(-0.012 * (wl - 400))
    aph = chl * bricaud_astar(chl[..., 0], wl)
    iop = case1.iops(chl[..., 0], wl, sst=sst)
    return (aw + ad + as_ + aph + iop["bbw"] + iop["bbp"]) / mu


def arrigo08(PAR, chl, lat, yd, sst, mld, ice=0.0, ekmax=EKMAX_UMOL, surface_loss=0.0,
             zmax=100.0, dz=1.0, nt=24, wavelengths=WAVELENGTHS, full_output=False):
    """Daily NPP of Arrigo et al. (2008) on a 1 m, hourly grid.

    Growth ``G = Gmax(T) [1 - exp(-PUR / Ek')]`` with photoacclimated Ek', times
    carbon from Chl with C:Chl = 88.5.

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    sst : float
        Sea surface temperature [degrees C].
    mld : float
        Mixed-layer depth [m].
    ice : float, optional
        Sea-ice fraction that blocks light. Default 0.
    ekmax : float, optional
        Maximum Ek' [umol photons m-2 s-1]. Default 80.
    surface_loss : float, optional
        Fraction of PAR lost at the surface. Default 0.
    zmax : float, optional
        Deepest depth [m]. Default 100.
    dz : float, optional
        Depth step [m]. Default 1.
    nt : int, optional
        Time steps over the day. Default 24.
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 400-700 nm at 10 nm.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP`` and ``z``,
        ``chl_z``, ``PAR_z``, ``PUR``, ``pur_star``, ``Ek``, ``pp_z``, ``gmax`` and
        ``DL``.
    """
    return _run(PAR, chl, lat, yd, sst, mld, ice, ekmax, surface_loss, zmax, dz, nt,
                wavelengths, full_output, c_chl=C_CHL, version=2008, nlim=1.0)


def arrigo98(PAR, chl, lat, yd, sst, ice=0.0, ekmax=EKMAX_UMOL, surface_loss=0.0,
             nlim=1.0, zmax=150.0, dz=1.0, nt=24, wavelengths=WAVELENGTHS,
             full_output=False):
    """Daily NPP of the Southern Ocean model of Arrigo et al. (1998).

    The parent of `arrigo08`: the same growth-rate formulation (Eqs. 2-11 of Arrigo
    et al. 1998, JGR 103, 15587) with C:Chl = 75, Chl uniform with depth, PUR*
    averaged over the photoperiod at each depth (no mixing of the light history
    through the mixed layer) and integration to the 1 % light depth. The resource
    term is the smaller of the light term and a Monod nutrient term built from
    climatological nitrate or silicic acid (Eqs. 5-6); its half-saturation
    constants are not reproduced here, so the nutrient term is an input (default
    1, nutrient-replete, as for most of the Southern Ocean).

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    chl : float
        Surface Chl, uniform with depth [mg m-3].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    sst : float
        Temperature [degrees C].
    ice : float, optional
        Sea-ice fraction; above 0.1 the pixel is masked. Default 0.
    ekmax : float, optional
        Maximum Ek' [umol photons m-2 s-1]. Default 80.
    surface_loss : float, optional
        Fraction of PAR reflected at the surface. Default 0.
    nlim : float, optional
        Nutrient limitation term, 0-1 (Eq. 6). Default 1.
    zmax : float, optional
        Deepest depth [m]. Default 150.
    dz : float, optional
        Depth step [m]. Default 1.
    nt : int, optional
        Time steps over the day. Default 24.
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 400-700 nm at 10 nm.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]; as `arrigo08` with `full_output`.
    """
    return _run(PAR, chl, lat, yd, sst, np.inf, ice, ekmax, surface_loss, zmax, dz, nt,
                wavelengths, full_output, c_chl=75.0, version=1998, nlim=nlim)


def _run(PAR, chl, lat, yd, sst, mld, ice, ekmax, surface_loss, zmax, dz, nt,
         wavelengths, full_output, c_chl, version, nlim):
    """Shared core of `arrigo08` and `arrigo98`.

    Parameters
    ----------
    PAR, chl, lat, yd, sst, mld, ice, ekmax, surface_loss, zmax, dz, nt, wavelengths
        As `arrigo08`.
    full_output : bool
        Return a dict of intermediate fields.
    c_chl : float
        C:Chl [g g-1].
    version : {1998, 2008}
        1998: uniform Chl, PUR* local, integration to the 1 % light depth; 2008:
        the Eq. 1 profile and PUR* averaged through the mixed layer.
    nlim : float
        Nutrient limitation term (1998 only).

    Returns
    -------
    float or dict
        As `arrigo08`.
    """
    if ice > 0.1:
        return dict(NPP=np.nan) if full_output else np.nan
    DL = daylength_hours(lat, yd)
    if PAR <= 0 or DL <= 0:
        return dict(NPP=0.0) if full_output else 0.0
    wl = np.asarray(wavelengths, float)
    z = np.arange(0, zmax + dz / 2, dz)
    cz = chl_profile(chl, z, mld) if version == 2008 else np.full(z.size, float(chl))

    frac = (np.arange(nt) + 0.5) / nt
    dt = DL / nt
    cosz = solar_cosine(lat, yd, frac)
    # h-1, integrates to 1 per day
    w = cosz / (cosz.sum() * dt)
    Ed0 = PAR * (1 - surface_loss) * w                                # mol m-2 h-1
    mu = refracted_mu(cosz)
    S = par_spectrum(wl)
    astar = bricaud_astar(cz, wl)                              # (z, l)
    weight = astar / astar.max(axis=1, keepdims=True)
    Kd = np.stack([kd_spectrum(cz, m, wl, sst) for m in mu])          # (t, z, l)
    tau = np.concatenate([np.zeros((nt, 1, wl.size)),
                          np.cumsum(0.5 * (Kd[:, 1:] + Kd[:, :-1]) * dz, axis=1)],
                         axis=1)
    Ed = Ed0[:, None, None] * S * np.exp(-tau)
    # (t, z) mol m-2 h-1
    PUR = np.trapezoid(Ed * weight, wl, axis=2)
    pur_umol = PUR / 3600e-6

    pur_star = pur_umol.mean(axis=0)                                  # photoperiod mean
    ml = z <= mld
    if version == 2008 and ml.any():
        pur_star = np.where(ml, pur_star[ml].mean(), pur_star)
    Ek = ek_prime(pur_star, ekmax)
    L = 1 - np.exp(-pur_umol / Ek)
    if version == 1998:
        L = np.minimum(L, nlim)
    G = eppley_gmax(sst) / 24.0 * L                                          # h-1
    pp_z = (cz * c_chl * G).sum(axis=0) * dt                          # mg C m-3 d-1
    if version == 1998:
        par_z = np.trapezoid(Ed, wl, axis=2)[nt // 2]
        keep = par_z >= 0.01 * par_z[0]
        z, pp_z, cz = z[keep], pp_z[keep], cz[keep]
        PUR, Ek, pur_star, Ed = PUR[:, keep], Ek[keep], pur_star[keep], Ed[:, keep]
    NPP = float(np.trapezoid(pp_z, z))
    if not full_output:
        return NPP
    return dict(NPP=NPP, z=z, pp_z=pp_z, chl_z=cz, PUR=PUR, Ek=Ek, pur_star=pur_star,
                gmax=float(eppley_gmax(sst)), DL=DL, PAR_z=np.trapezoid(Ed, wl, axis=2))
