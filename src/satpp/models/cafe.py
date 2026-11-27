"""
CAFE net primary production model (Silsbe et al. 2016, GBC, doi:10.1002/2016GB005521).

Vectorised Python version of the OSU reference code `opp_cafe.c`
(https://orca.science.oregonstate.edu/cafe.code.php). With the default flags
it reproduces the C code to ~1e-9 (relative). The flags switch on corrections
for the issues found when comparing code and paper:

    fix_daylength      The irradiance in tanh(Ek/E) is a dose per unit *fraction of
                       daylight* (pi/2*PAR*sin(pi*t)), while Ek is a true rate
                       (umol m-2 s-1 * 0.0864). Divides E by DL so both are rates.
    spectral_factor    Undocumented constant in the spectral correction (C code: 1.3,
                       paper Eq. 16: none). Set to 1.0 to follow the paper.
    fix_light_below_mld  The C code recomputes absorbed light below the MLD after the
                       aphi adjustment (Step 9) but not the irradiance used in tanh().
                       The paper says both are recomputed.
    nt                 Number of time steps from sunrise to sunset (C: 51, paper: 101).

Units follow the C code: PAR [mol photons m-2 d-1], NPP [mg C m-2 d-1].

Guards (not in the C code): returns NaN for PAR*0.95 <= 0.1 mol m-2 d-1 (the
euphotic depth, defined as the 0.1 mol m-2 d-1 isolume, would be <= 0), for
day length 0, and for non-positive aph_443 or chl.
"""
import numpy as np

from ..astronomy.solar import (  # noqa: F401
    daylength_days,
    declination_rad,
    noon_zenith_deg,
)
from ..light.spectra import PAR_SPECTRUM
from ..optics.attenuation import kd_lee2005, kdpar_morel2007
from ..optics.phytoplankton import A_BRICAUD, E_BRICAUD
from ..optics.water import AW_10NM as AW
from ..optics.water import SALINITY, betasw_ZHH2009
from ..units import UMOL_S_TO_MOL_D  # noqa: F401

WAVELENGTHS = np.arange(400, 701, 10.0)

S_DG = 0.018                  # spectral slope of adg [nm-1]
PHIMAX_RANGE = (0.018, 0.030) # mol C (mol photons)-1, at Ek = 150 and 10 umol m-2 s-1
EK_RANGE_UMOL = (150.0, 10.0)


def trapz_w(x, dl=10.0):
    """Trapezoidal integral over the last (wavelength) axis, as in the C code.

    Parameters
    ----------
    x : ndarray
        Values on the 10 nm grid.
    dl : float, optional
        Wavelength step [nm]. Default 10.

    Returns
    -------
    float or ndarray
        Integral over wavelength.
    """
    return dl * (x[..., 1:] + x[..., :-1]).sum(-1) / 2


# --------------------------------------------------------------------------------------
# Optics
# --------------------------------------------------------------------------------------
def aphi_spectrum(aph_443, chl, wavelengths=WAVELENGTHS):
    """Phytoplankton absorption from GIOP aph(443) with the Chl-dependent Bricaud shape.

    Parameters
    ----------
    aph_443 : float
        Phytoplankton absorption at 443 nm [m-1].
    chl : float
        Chl [mg m-3].
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 400-700 nm at 10 nm.

    Returns
    -------
    ndarray
        Absorption [m-1].
    """
    A = np.interp(wavelengths, WAVELENGTHS, A_BRICAUD)
    E = np.interp(wavelengths, WAVELENGTHS, E_BRICAUD)
    return aph_443 * A * chl ** E / (0.03711 * chl ** 0.61479)


def iops(aph_443, adg_443, bbp_443, bbp_s, chl, sst, wavelengths=WAVELENGTHS):
    """Spectral IOPs at the model wavelengths (Step 2).

    Parameters
    ----------
    aph_443 : float
        Phytoplankton absorption at 443 nm [m-1].
    adg_443 : float
        CDOM + detritus absorption at 443 nm [m-1].
    bbp_443 : float
        Particulate backscattering at 443 nm [m-1].
    bbp_s : float
        Spectral slope of particulate backscattering.
    chl : float
        Surface Chl [mg m-3].
    sst : float
        Sea surface temperature [degrees C].
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 400-700 nm at 10 nm.

    Returns
    -------
    dict
        ``aw``, ``aphi``, ``adg``, total ``a``, ``bbw``, ``bbp`` and total ``bb``
        [m-1].
    """
    aw = np.interp(wavelengths, WAVELENGTHS, AW)
    aphi = aphi_spectrum(aph_443, chl, wavelengths)
    adg = adg_443 * np.exp(-S_DG * (wavelengths - 443))
    bbw = betasw_ZHH2009(wavelengths, SALINITY, sst) / 2
    bbp = bbp_443 * (443 / wavelengths) ** bbp_s
    return dict(aw=aw, aphi=aphi, adg=adg, a=aw + aphi + adg, bbw=bbw, bbp=bbp,
                bb=bbw + bbp)


# --------------------------------------------------------------------------------------
# Photoacclimation (Behrenfeld et al. 2016, as implemented in the C code)
# --------------------------------------------------------------------------------------
def ek_profile(PAR, DL, kdpar, mld, zeu, zseq):
    """Photoacclimated Ek(z) (Behrenfeld et al. 2016, Eqs. 14 and 17).

    The mixed-layer value follows the daylight-mean PAR, is modified when the MLD
    is shallower than Zeu, and decreases linearly with daily light below the MLD to
    10 umol m-2 s-1 at 0.1 mol m-2 d-1.

    Parameters
    ----------
    PAR : float
        Daily PAR [mol photons m-2 d-1].
    DL : float
        Day length [d].
    kdpar : float
        K_PAR [m-1].
    mld : float
        Mixed-layer depth [m].
    zeu : float
        Euphotic depth [m].
    zseq : ndarray
        Depths [m].

    Returns
    -------
    ndarray
        Ek [umol photons m-2 s-1] at `zseq`.
    """
    par_h = PAR * 0.95 / (DL * 24)                       # mol m-2 h-1 during daylight
    IML = par_h * np.exp(-0.5 * kdpar * mld)
    Ek = np.full_like(zseq, max(19 * np.exp(0.038 * par_h ** 0.45 / kdpar), 10.0),
                      dtype=float)
    if mld < zeu:
        Eg_mld = (PAR / DL) * np.exp(-kdpar * mld)
        Eg = (PAR / DL) * np.exp(-kdpar * zseq)
        Ek = Ek * (1 + np.exp(-0.15 * par_h)) / (1 + np.exp(-3 * IML))
        Ek = np.where(zseq > mld, 10 + (Ek - 10) / (Eg_mld - 0.1) * (Eg - 0.1), Ek)
        Ek = np.maximum(Ek, 10.0)
    return Ek


def phimax_from_ek(Ek_umol):
    """Maximum quantum yield, linear in Ek between 10 and 150 umol m-2 s-1.

    Parameters
    ----------
    Ek_umol : float or array_like
        Ek [umol photons m-2 s-1].

    Returns
    -------
    float or ndarray
        phi_max [mol C (mol photons)-1], between 0.018 and 0.030.
    """
    (p_lo, p_hi), (e_hi, e_lo) = PHIMAX_RANGE, EK_RANGE_UMOL
    slope = (p_hi - p_lo) / (e_lo - e_hi)
    return np.clip(p_hi + (Ek_umol - e_lo) * slope, p_lo, p_hi)


def aphi_factor(Ek, zseq, mld, zeu):
    """Increase of aph below the mixed layer (Eq. 18).

    ``aph(z > MLD) = aph(MLD) (1 + 0.15 Ek(MLD) / Ek(z))``; note the 15 % step at
    the MLD.

    Parameters
    ----------
    Ek : ndarray
        Ek [umol photons m-2 s-1] on `zseq`.
    zseq : ndarray
        Depths [m].
    mld : float
        Mixed-layer depth [m].
    zeu : float
        Euphotic depth [m].

    Returns
    -------
    ndarray
        Multiplier of aph at `zseq`; all ones when the MLD is below Zeu.
    """
    if mld >= zeu:
        return np.ones_like(zseq)
    return np.where(zseq > mld, 1 + Ek[0] / Ek * 0.15, 1.0)


# --------------------------------------------------------------------------------------
# Main model
# --------------------------------------------------------------------------------------
def cafe(PAR, chl, mld, lat, yd, aph_443, adg_443, bbp_443, bbp_s, sst,
         fix_daylength=False, spectral_factor=1.3, fix_light_below_mld=False,
         nt=51, nz=101, full_output=False):
    """Daily NPP from the CAFE model (Silsbe et al. 2016).

    The default flags reproduce opp_cafe.c.

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    mld : float
        Mixed-layer depth [m].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    aph_443 : float
        Phytoplankton absorption at 443 nm [m-1].
    adg_443 : float
        CDOM + detritus absorption at 443 nm [m-1].
    bbp_443 : float
        Particulate backscattering at 443 nm [m-1].
    bbp_s : float
        Spectral slope of particulate backscattering.
    sst : float
        Sea surface temperature [degrees C].
    fix_daylength : bool, optional
        Divide the irradiance in tanh(Ek/E) by the day length so that it is a rate,
        like Ek. Default False (the C code's behaviour).
    spectral_factor : float, optional
        Spectral correction of KPUR. Default 1.3.
    fix_light_below_mld : bool, optional
        Also recompute the irradiance in tanh() below the MLD after aph is raised
        there, as the paper describes. Default False (the C code recomputes only the
        absorbed light).
    nt : int, optional
        Time steps over the day. Default 51.
    nz : int, optional
        Depth steps to the euphotic depth. Default 101.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP`` and the IOPs,
        light fields ``E_tzw``, ``E_tz``, ``AP_tz``, ``Ek_umol``, ``phimax``, ``KPUR``,
        ``NPP_tz``, ``NPP_z`` on ``zseq`` and ``tseq``, ``kd``, ``kdpar``, ``zeu`` and
        ``DL``.
    """
    if not (PAR * 0.95 > 0.1 and aph_443 > 0 and chl > 0):
        return dict(NPP=np.nan) if full_output else np.nan
    wl = WAVELENGTHS
    o = iops(aph_443, adg_443, bbp_443, bbp_s, chl, sst)
    aphi, a, bb = o["aphi"], o["a"], o["bb"]

    # Step 3: absorbed energy, all light absorbed in a homogeneous column (Eq. 7)
    Q_PAR = trapz_w(PAR_SPECTRUM * aphi / a) * PAR * 0.95

    # Step 4: day length, Kd, euphotic depth (0.1 mol m-2 d-1 isolume)
    DL = daylength_days(lat, yd)
    if DL <= 0:
        return dict(NPP=np.nan) if full_output else np.nan
    solzen = noon_zenith_deg(lat, yd)
    kd = kd_lee2005(a, bb, solzen)
    kdpar = kdpar_morel2007(kd[wl == 490][0])
    zeu = -np.log(0.1 / (PAR * 0.95)) / kdpar

    # Step 5: light field E(t,z,l) = pi/2 PAR sin(pi t) exp(-Kd z) and the scalar factor
    # Eu
    zseq = np.arange(nz) / (nz - 1) * np.ceil(zeu)
    tseq = np.arange(nt) / (nt - 1)
    delz, dt = zseq[1] - zseq[0], tseq[1] - tseq[0]
    E0 = np.pi / 2 * PAR * 0.95 * PAR_SPECTRUM
    E_tzw = E0 * np.sin(np.pi * tseq)[:, None, None] * np.exp(-kd * zseq[:, None])[None]
    AP_tzw = E_tzw * aphi
    E_tz, AP_tz = trapz_w(E_tzw), trapz_w(AP_tzw)
    AP_z = dt * (AP_tz[1:] + AP_tz[:-1]).sum(0) / 2
    AP = delz * (AP_z[1:] + AP_z[:-1]).sum() / 2
    Eu = Q_PAR / AP
    E_tz, AP_tz = E_tz * Eu, AP_tz * Eu

    # Step 6: Ek(z) [umol m-2 s-1], converted to mol m-2 d-1
    Ek_umol = ek_profile(PAR, DL, kdpar, mld, zeu, zseq)
    Ek = Ek_umol * UMOL_S_TO_MOL_D

    # Step 7: spectral correction, KPUR/E_PAR = factor * Ek / PUR (C uses time index
    # nt//2 - 1)
    ti = (nt - 1) // 2 - 1
    corr = trapz_w(AP_tzw[ti]) / (trapz_w(E_tzw[ti]) * aphi.mean())
    KPUR = Ek / (corr / spectral_factor)

    # Step 8: phi_max from Ek
    phimax = phimax_from_ek(Ek_umol)

    # Step 9: increase aphi below the MLD, recompute light and absorbed light layer by
    # layer
    fact = aphi_factor(Ek, zseq, mld, zeu)
    if mld < zeu:
        a2 = o["aw"] + aphi * fact[:, None] + o["adg"]
        kd2 = kd_lee2005(a2, bb, solzen)
        att = np.ones((nz, wl.size))
        att[1:] = np.cumprod(np.exp(-kd2[1:] * delz), axis=0)
        E2_tzw = E_tzw[:, :1, :] * att[None]
        AP_tz2 = trapz_w(E2_tzw * aphi * fact[None, :, None]) * Eu
        if fix_light_below_mld:
            E_tz = trapz_w(E2_tzw) * Eu
    else:
        AP_tz2 = AP_tz

    # Step 10: NPP = phimax * absorbed * tanh(KPUR / E)
    E_sat = E_tz / DL if fix_daylength else E_tz
    with np.errstate(divide="ignore"):
        NPP_tz = phimax * AP_tz2 * np.tanh(KPUR / E_sat) * 12000
    NPP_z = dt * (NPP_tz[1:] + NPP_tz[:-1]).sum(0) / 2
    NPP = delz * (NPP_z[1:] + NPP_z[:-1]).sum() / 2
    if not full_output:
        return NPP
    return dict(NPP=NPP, NPP_z=NPP_z, NPP_tz=NPP_tz, zseq=zseq, tseq=tseq, DL=DL,
                solzen=solzen, kd=kd, kdpar=kdpar, zeu=zeu, Eu=Eu, Q_PAR=Q_PAR,
                Ek_umol=Ek_umol, KPUR=KPUR, spectral_corr=corr, phimax=phimax,
                aphi_fact=fact, E_tz=E_tz, AP_tz=AP_tz2, E_tzw=E_tzw, wavelengths=wl,
                **o)
