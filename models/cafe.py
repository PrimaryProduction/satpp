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

WAVELENGTHS = np.arange(400, 701, 10.0)

# Pure water absorption [m-1] (Pope & Fry 1997), as in opp_cafe.c
AW = np.array([0.00663, 0.00473, 0.00454, 0.00495, 0.00635, 0.00922, 0.00979, 0.0106, 0.0127,
               0.015, 0.0204, 0.0325, 0.0409, 0.0434, 0.0474, 0.0565, 0.0619, 0.0695,
               0.0896, 0.1351, 0.2224, 0.2644, 0.2755, 0.2916, 0.3108, 0.34, 0.41, 0.439, 0.465,
               0.516, 0.624])
# Bricaud et al. (1998) coefficients: aphi(l) = A(l) * chl**E(l)
A_BRICAUD = np.array([0.0241, 0.0287, 0.0328, 0.0359, 0.0378, 0.0350, 0.0328, 0.0309, 0.0281,
                      0.0254, 0.0210, 0.0162, 0.0126, 0.0103, 0.0085, 0.0070, 0.0057, 0.0050,
                      0.0051, 0.0054, 0.0052, 0.0055, 0.0061, 0.0066, 0.0071, 0.0078, 0.0108,
                      0.0174, 0.0161, 0.0069, 0.0025])
E_BRICAUD = np.array([0.6877, 0.6834, 0.6664, 0.6478, 0.6266, 0.5993, 0.5961, 0.5970, 0.5890,
                      0.6074, 0.6529, 0.7212, 0.7939, 0.8500, 0.9036, 0.9312, 0.9345, 0.9298,
                      0.8933, 0.8589, 0.8410, 0.8548, 0.8704, 0.8638, 0.8524, 0.8155, 0.8233,
                      0.8138, 0.8284, 0.9255, 1.0286])
# Spectral shape of PAR [nm-1] (ASTM G173), integrates to ~1 over 400-700 nm
PAR_SPECTRUM = np.array([0.00227, 0.00218, 0.00239, 0.00189, 0.00297, 0.00348, 0.00345,
                         0.00344, 0.00373, 0.00377, 0.00362, 0.00364, 0.00360, 0.00367,
                         0.00354, 0.00368, 0.00354, 0.00357, 0.00363, 0.00332, 0.00358,
                         0.00357, 0.00359, 0.00340, 0.00350, 0.00332, 0.00342, 0.00347,
                         0.00342, 0.00290, 0.00314])
UMOL_S_TO_MOL_D = 0.0864      # 1 umol m-2 s-1 sustained for 24 h = 0.0864 mol m-2 d-1
SALINITY = 32.5               # fixed salinity for pure-seawater backscatter (paper and code)
S_DG = 0.018                  # spectral slope of adg [nm-1]
PHIMAX_RANGE = (0.018, 0.030) # mol C (mol photons)-1, at Ek = 150 and 10 umol m-2 s-1
EK_RANGE_UMOL = (150.0, 10.0)


def trapz_w(x, dl=10.0):
    """Trapezoidal integral over the last (wavelength) axis, as in the C code."""
    return dl * (x[..., 1:] + x[..., :-1]).sum(-1) / 2


# --------------------------------------------------------------------------------------
# Optics
# --------------------------------------------------------------------------------------
def betasw_ZHH2009(lam, S=SALINITY, Tc=20.0):
    """Total scattering of pure seawater [m-1] (Zhang, Hu & He 2009). Backscatter = /2."""
    Na = 6.0221417930e23; Kbz = 1.3806503e-23; Tk = Tc + 273.15; M0 = 18e-3; delta = 0.039
    lam = np.asarray(lam, dtype=float)
    n_air = 1.0 + (5792105.0 / (238.0185 - 1 / (lam / 1e3) ** 2)
                   + 167917.0 / (57.362 - 1 / (lam / 1e3) ** 2)) / 1e8
    n0, n1, n2, n3, n4 = 1.31405, 1.779e-4, -1.05e-6, 1.6e-8, -2.02e-6
    n5, n6, n7, n8, n9 = 15.868, 0.01155, -0.00423, -4382, 1.1455e6
    nsw = (n0 + (n1 + n2 * Tc + n3 * Tc ** 2) * S + n4 * Tc ** 2
           + (n5 + n6 * S + n7 * Tc) / lam + n8 / lam ** 2 + n9 / lam ** 3) * n_air
    dnswds = (n1 + n2 * Tc + n3 * Tc ** 2 + n6 / lam) * n_air
    kw = 19652.21 + 148.4206 * Tc - 2.327105 * Tc ** 2 + 1.360477e-2 * Tc ** 3 - 5.155288e-5 * Tc ** 4
    g0 = 54.6746 - 0.603459 * Tc + 1.09987e-2 * Tc ** 2 - 6.167e-5 * Tc ** 3
    g1 = 7.944e-2 + 1.6483e-2 * Tc - 5.3009e-4 * Tc ** 2
    IsoComp = 1 / (kw + g0 * S + g1 * S ** 1.5) * 1e-5
    rho = (999.842594 + 6.793952e-2 * Tc - 9.09529e-3 * Tc ** 2 + 1.001685e-4 * Tc ** 3
           - 1.120083e-6 * Tc ** 4 + 6.536332e-9 * Tc ** 5)
    rho += ((8.24493e-1 - 4.0899e-3 * Tc + 7.6438e-5 * Tc ** 2 - 8.2467e-7 * Tc ** 3 + 5.3875e-9 * Tc ** 4) * S
            + (-5.72466e-3 + 1.02270e-4 * Tc - 1.6546e-6 * Tc ** 2) * S ** 1.5 + 4.8314e-4 * S ** 2)
    dlnawds = ((-5.58651e-4 + 2.40452e-7 * Tc - 3.12165e-9 * Tc ** 2 + 2.40808e-11 * Tc ** 3)
               + 1.5 * (1.79613e-5 - 9.9422e-8 * Tc + 2.08919e-9 * Tc ** 2 - 1.39872e-11 * Tc ** 3) * S ** 0.5
               + 2 * (-2.31065e-6 - 1.37674e-9 * Tc - 1.93316e-11 * Tc ** 2) * S)
    n2w = nsw ** 2
    DFRI = (n2w - 1) * (1 + (2 / 3) * (n2w + 2) * (nsw / 3 - (1 / 3) / nsw) ** 2)
    beta_df = np.pi ** 2 / 2 * (lam * 1e-9) ** -4 * Kbz * Tk * IsoComp * DFRI ** 2 * (6 + 6 * delta) / (6 - 7 * delta)
    flu_con = S * M0 * dnswds ** 2 / rho / (-dlnawds) / Na
    beta_cf = 2 * np.pi ** 2 * (lam * 1e-9) ** -4 * nsw ** 2 * flu_con * (6 + 6 * delta) / (6 - 7 * delta)
    return 8 * np.pi / 3 * (beta_df + beta_cf) * (2 + delta) / (1 + delta)


def aphi_spectrum(aph_443, chl, wavelengths=WAVELENGTHS):
    """Phytoplankton absorption [m-1]: GIOP aph(443) with the Chl-dependent Bricaud shape."""
    A = np.interp(wavelengths, WAVELENGTHS, A_BRICAUD)
    E = np.interp(wavelengths, WAVELENGTHS, E_BRICAUD)
    return aph_443 * A * chl ** E / (0.03711 * chl ** 0.61479)


def iops(aph_443, adg_443, bbp_443, bbp_s, chl, sst, wavelengths=WAVELENGTHS):
    """Step 2: spectral IOPs at the model wavelengths."""
    aw = np.interp(wavelengths, WAVELENGTHS, AW)
    aphi = aphi_spectrum(aph_443, chl, wavelengths)
    adg = adg_443 * np.exp(-S_DG * (wavelengths - 443))
    bbw = betasw_ZHH2009(wavelengths, SALINITY, sst) / 2
    bbp = bbp_443 * (443 / wavelengths) ** bbp_s
    return dict(aw=aw, aphi=aphi, adg=adg, a=aw + aphi + adg, bbw=bbw, bbp=bbp, bb=bbw + bbp)


def kd_lee2005(a, bb, solzen_deg):
    """Lee et al. (2005) Kd [m-1]; m0 = 1 + 0.005*theta_s, m1..m3 = 4.18, 0.52, 10.8."""
    m0 = abs(1 + 0.005 * solzen_deg)
    return m0 * a + 4.18 * (1 - 0.52 * np.exp(-10.8 * a)) * bb


def kdpar_morel2007(kd490):
    """Kd(PAR) from Kd(490), Morel et al. (2007) Eq. 9' (used by the C code, not in the paper)."""
    return 0.0665 + 0.874 * kd490 - 0.00121 / kd490


# --------------------------------------------------------------------------------------
# Astronomy (C code conventions)
# --------------------------------------------------------------------------------------
def declination_rad(yd):
    return 23.5 * np.cos(2 * np.pi * (yd - 172) / 365) * np.pi / 180


def daylength_days(lat, yd):
    x = np.clip(-np.tan(np.deg2rad(lat)) * np.tan(declination_rad(yd)), -1, 1)
    return np.arccos(x) / np.pi


def noon_zenith_deg(lat, yd):
    """Solar zenith angle at noon [degrees] (the C code's cos(pi) construction reduces to this)."""
    return abs(lat - np.rad2deg(declination_rad(yd)))


# --------------------------------------------------------------------------------------
# Photoacclimation (Behrenfeld et al. 2016, as implemented in the C code)
# --------------------------------------------------------------------------------------
def ek_profile(PAR, DL, kdpar, mld, zeu, zseq):
    """Ek(z) [umol m-2 s-1]. Mixed-layer value from daylight-mean PAR in mol m-2 h-1,
    modified when MLD < Zeu (Eq. 14), and decreasing linearly with daily light below the
    MLD to 10 umol m-2 s-1 at 0.1 mol m-2 d-1 (Eq. 17)."""
    par_h = PAR * 0.95 / (DL * 24)                       # mol m-2 h-1 during daylight
    IML = par_h * np.exp(-0.5 * kdpar * mld)
    Ek = np.full_like(zseq, max(19 * np.exp(0.038 * par_h ** 0.45 / kdpar), 10.0), dtype=float)
    if mld < zeu:
        Eg_mld = (PAR / DL) * np.exp(-kdpar * mld)
        Eg = (PAR / DL) * np.exp(-kdpar * zseq)
        Ek = Ek * (1 + np.exp(-0.15 * par_h)) / (1 + np.exp(-3 * IML))
        Ek = np.where(zseq > mld, 10 + (Ek - 10) / (Eg_mld - 0.1) * (Eg - 0.1), Ek)
        Ek = np.maximum(Ek, 10.0)
    return Ek


def phimax_from_ek(Ek_umol):
    """phi_max [mol C (mol photons)-1], linear in Ek between 10 and 150 umol m-2 s-1."""
    (p_lo, p_hi), (e_hi, e_lo) = PHIMAX_RANGE, EK_RANGE_UMOL
    slope = (p_hi - p_lo) / (e_lo - e_hi)
    return np.clip(p_hi + (Ek_umol - e_lo) * slope, p_lo, p_hi)


def aphi_factor(Ek, zseq, mld, zeu):
    """Eq. 18: aphi(z > MLD) = aphi(MLD) * (1 + 0.15 Ek(MLD)/Ek(z)). Note the 15 % step at the MLD."""
    if mld >= zeu:
        return np.ones_like(zseq)
    return np.where(zseq > mld, 1 + Ek[0] / Ek * 0.15, 1.0)


# --------------------------------------------------------------------------------------
# Main model
# --------------------------------------------------------------------------------------
def cafe(PAR, chl, mld, lat, yd, aph_443, adg_443, bbp_443, bbp_s, sst,
         fix_daylength=False, spectral_factor=1.3, fix_light_below_mld=False,
         nt=51, nz=101, full_output=False):
    """Daily NPP [mg C m-2 d-1] from the CAFE model.

    Default flags reproduce opp_cafe.c. Set full_output=True for all intermediate fields.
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

    # Step 5: light field E(t,z,l) = pi/2 PAR sin(pi t) exp(-Kd z) and the scalar factor Eu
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

    # Step 7: spectral correction, KPUR/E_PAR = factor * Ek / PUR (C uses time index nt//2 - 1)
    ti = (nt - 1) // 2 - 1
    corr = trapz_w(AP_tzw[ti]) / (trapz_w(E_tzw[ti]) * aphi.mean())
    KPUR = Ek / (corr / spectral_factor)

    # Step 8: phi_max from Ek
    phimax = phimax_from_ek(Ek_umol)

    # Step 9: increase aphi below the MLD, recompute light and absorbed light layer by layer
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
    return dict(NPP=NPP, NPP_z=NPP_z, NPP_tz=NPP_tz, zseq=zseq, tseq=tseq, DL=DL, solzen=solzen,
                kd=kd, kdpar=kdpar, zeu=zeu, Eu=Eu, Q_PAR=Q_PAR, Ek_umol=Ek_umol, KPUR=KPUR,
                spectral_corr=corr, phimax=phimax, aphi_fact=fact, E_tz=E_tz, AP_tz=AP_tz2,
                E_tzw=E_tzw, wavelengths=wl, **o)
