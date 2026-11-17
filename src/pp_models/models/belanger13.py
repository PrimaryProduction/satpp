"""Bélanger et al. (2013) spectral Arctic primary production model.

Arctic primary production model of Belanger, Babin & Tremblay (2013, Biogeosciences 10,
4087-4101, doi:10.5194/bg-10-4087-2013), a spectral Chl-based P-E model for optically
complex Arctic waters:

    PP  = Chl P^B_m integral_0^24h integral_{z(100%)}^{z(0.1%)}
              [1 - exp(-PUR(z,t)/E_k(z))] dz dt                               (Eq. 1)
    PUR = integral_400^700 E0(l,0-,t) exp(-Kd(l) z) a_ph(l)/a_ph(443) dl         (Eq. 2)
    E0  = Ed / mu_bar,  mu_bar = (a + b_b) / Kd
    P^B_m = 2.0 mg C (mg Chl)-1 h-1 (constant: no robust Arctic temperature dependence)
    E_k  photoacclimates to the mean daily PUR at each depth, following Arrigo et
         al. (1998)
    PAR(0-) and PP scaled by the open-water fraction (1 - SIC)
    3 h time steps, 12 optical depths to the 0.1 % light level

Substitutions, stated plainly:
  * a_ph(l) from Chl: Matsuoka et al. (2011) Arctic coefficients are not given in the
    paper; Bricaud et al. (1998) is used. a and b_b: Case-1 IOPs from Chl
    (pp_models.optics.case1) in place of QAA retrievals; Kd from Lee et al. (2005) at
    the sun angle of each time step.
  * E_k: Arrigo-type photoacclimation as in Arrigo et al. 2008
    (pp_models.physiology.photoacclimation) (E_k'max = 80 umol m-2 s-1, B with log10),
    applied to the daily-mean PUR at each depth (no mixed-layer averaging).
  * Surface light: daily satellite PAR spread over the day as cos(zenith) and given the
    ASTM spectral shape, instead of the SBDART cloud lookup table.
  * A finer depth grid (dz) instead of 12 optical depths; 8 time steps of 3 h by
    default.
  * The paper's PUR is normalised by a_ph(443), not by the maximum, so PUR < E0 weighted
    by absorption shape; this is kept.
Units: PAR mol photons m-2 d-1 above the surface (before the ice scaling). Returns mg C
m-2 d-1.
"""
import numpy as np

from ..astronomy.solar import daylength_hours, solar_cosine
from ..light.spectra import par_spectrum
from ..light.underwater import refracted_mu
from ..optics import case1
from ..optics.attenuation import kd_lee2005
from ..optics.case1 import WAVELENGTHS
from ..physiology.photoacclimation import EKMAX_UMOL, ek_prime

PBM = 2.0


def belanger13(PAR, chl, lat, yd, sic=0.0, sst=0.0, pbm=PBM, ekmax=EKMAX_UMOL,
               nt=8, dz=0.5, zmax=300.0, full_output=False):
    """Daily NPP of Bélanger et al. (2013) for ice-covered and open Arctic water.

    ``P = Chl PBm [1 - exp(-PUR / Ek')]`` with photoacclimated Ek', in 8 three-hour
    steps, with light reduced by the sea-ice fraction.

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
    sic : float, optional
        Sea-ice concentration (0-1). Default 0.
    sst : float, optional
        Temperature for seawater scattering [degrees C]. Default 0.
    pbm : float, optional
        Maximum Chl-specific rate [mg C (mg Chl)-1 h-1]. Default 2.
    ekmax : float, optional
        Maximum Ek' [umol photons m-2 s-1]. Default 80.
    nt : int, optional
        Time steps over the day. Default 8.
    dz : float, optional
        Depth step [m]. Default 0.5.
    zmax : float, optional
        Deepest depth [m]. Default 300.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP`` and
        ``z``, ``PAR_z``, ``PUR``, ``Ek``, ``pp_z`` and ``DL``.
    """
    DL = daylength_hours(lat, yd)
    if PAR <= 0 or DL <= 0 or sic >= 1:
        return dict(NPP=0.0) if full_output else 0.0
    wl = WAVELENGTHS
    iop = case1.iops(chl, wl, sst=sst)
    aph = iop["aph"]
    w443 = aph / np.interp(443, wl, aph)
    frac = (np.arange(nt) + 0.5) / nt
    dt = DL / nt
    cosz = solar_cosine(lat, yd, frac)
    Ed0 = PAR * (1 - sic) * cosz / (cosz.sum() * dt)                   # mol m-2 h-1
    zen = np.rad2deg(np.arccos(np.clip(refracted_mu(cosz), 1e-3, 1)))
    S = par_spectrum(wl)
    z = np.arange(0, zmax + dz / 2, dz)
    PUR = np.empty((nt, z.size))
    PARz = np.empty((nt, z.size))
    for k in range(nt):
        Kd = kd_lee2005(iop["a"], iop["bb"], zen[k])
        mubar = (iop["a"] + iop["bb"]) / Kd
        Ed = Ed0[k] * S * np.exp(-np.outer(z, Kd))                      # (z, l)
        PUR[k] = np.trapezoid(Ed / mubar * w443, wl, axis=1)
        PARz[k] = np.trapezoid(Ed, wl, axis=1)
    noon = PARz[nt // 2] / PARz[nt // 2, 0]
    keep = z <= (z[np.argmax(noon < 1e-3)] if np.any(noon < 1e-3) else z[-1])
    pur_umol = PUR / 3600e-6
    Ek = ek_prime(pur_umol.mean(axis=0), ekmax)
    pp_z = chl * pbm * (1 - np.exp(-pur_umol / Ek)).sum(axis=0) * dt     # mg C m-3 d-1
    NPP = float(np.trapezoid(pp_z[keep], z[keep]))
    if not full_output:
        return NPP
    return dict(NPP=NPP, z=z[keep], pp_z=pp_z[keep], Ek=Ek[keep], PUR=PUR[:, keep],
                PAR_z=PARz[:, keep], DL=DL)
