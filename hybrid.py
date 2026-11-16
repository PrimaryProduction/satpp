"""
Hybrid PSM / CAFE / AbPM / WRM primary production framework.

Production at depth z and time t is written in one form for PSM and CAFE:

    S(z,t)    light-limited rate   (what production would be if nothing saturated)
    Pmax(z)   light-saturated rate
    P(z,t)  = Pmax * f(S / Pmax)

with three interchangeable P-I shapes f:
    'exp'    : 1 - exp(-x)            (Platt et al. 1980, PSM)
    'jassby' : tanh(x)                (Jassby & Platt 1976)
    'cafe'   : x * tanh(1/x)          (implied by CAFE's phi = phi_max * tanh(Ek/E))

and interchangeable components (AbPM's physiology works on daily doses and returns P directly):

    optics      'psm'  : shifted-Gaussian Chl(z) x Brewin size-class a*(l), CDOM tied
                         to aphi(440), Chl-based particle backscatter (light_profile.py)
                'cafe' : satellite IOPs (GIOP aph443 with Bricaud shape, adg443, bbp443),
                         uniform in the mixed layer, aphi raised below the MLD (Eq. 18)
                'abpm' : QAA-style IOPs: aph(443) with the Lee et al. (1998) shape, constant
                         with depth, adg slope 0.015, bbp443
    light       'psm'  : Bird clear-sky direct + diffuse spectra scaled to daily PAR,
                         Fresnel reflection, real solar zenith at every time step,
                         K = (a + bb)/mu_d, scalar irradiance = Ed/mu_d
                'cafe' : sinusoidal day, ASTM spectrum, 0.95 surface loss, Lee et al. (2005)
                         Kd at noon zenith, scalar factor Eu from Q_PAR (Eq. 11)
                'abpm' : sinusoidal day, ASTM spectrum, no surface loss, Lee et al. (2005) Kd
                         at the mean daylight zenith, downwelling irradiance (no scalar factor)
                'wrm'  : sinusoidal day, ASTM spectrum, no surface loss, Kd(l) from Kd(490) with
                         Austin & Petzold (1986), constant with depth, scalar irradiance = Ed/0.8
    physiology  'psm'  : alpha^B, P^B_m per unit Chl; spectral alpha^B(l) = alpha^B a*(l)/abar*
                'cafe' : phi_max(Ek), Ek from the Behrenfeld et al. (2016) photoacclimation
                         model, saturation tested against PUR = int(aphi E0)/abar_phi
                'wrm'  : WRMe (Mili, Lohrenz et al. 2026): P^aph_max and phi_max from Kd(490)
                         (northern Gulf of Mexico fits), Pmax = aph(440) P^aph_max, exponential shape
                'abpm' : phi(z) = phi_m K_phi/(K_phi + PARday(z)) exp(-nu PARday(z)) applied to the
                         absorbed light (Kiefer & Mitchell 1983; Wu et al. 2024). Light saturation is
                         a function of the DAILY light dose, so there is no P-I shape in time.

Everything is computed as true instantaneous rates: irradiance in umol photons m-2 s-1,
production in mg C m-3 h-1, integrated over the actual day length. CAFE's day-length
quirk can be reproduced with osu_daylength=True and its constant with spectral_factor=1.3.

Exact links between the two parameterisations (43.2 = 12 mg C/mmol * 3600 s/h / 1000):
    phi   = alpha^B / (43.2 * abar*)          Ek    = P^B_m / alpha^B
    alpha^B = 43.2 * phi * abar*              P^B_m = alpha^B * Ek
"""

import numpy as np
import pandas as pd

from models import config, chlorophyll, absorption, scatter, daylight, surface_light, cafe, abpm, wrm, cbpm

MGC_H_PER_UMOLC_S = 43.2          # umol C m-3 s-1  ->  mg C m-3 h-1
EINST_H_TO_UMOL_S = 1e6 / 3600.0  # Einst m-2 h-1   ->  umol m-2 s-1
W_TO_EINST_H = 2.77 * 36.0 / 6022.0  # legacy PSM: alpha^B per (W m-2) -> per (Einst m-2 h-1) uses 1/this


# --------------------------------------------------------------------------------------
# Scenario and helpers
# --------------------------------------------------------------------------------------
def scenario(date, lat, PAR, chl, mld, sst=15.0, sigma=24.0, rho=0.1, z_m=60.0,
             yellow_substance=0.3, alpha_b=0.03, pbm=4.0, iops=None, zno3=None, name=""):
    """Bundle the inputs both models need. alpha_b in mg C mg Chl-1 h-1 (umol m-2 s-1)-1,
    pbm in mg C mg Chl-1 h-1 (Kulk et al. 2020 units). If iops is None, GIOP-like IOPs
    consistent with the PSM bio-optics are derived from chl (case1_iops)."""
    s = dict(name=name, date=pd.to_datetime(date), lat=lat, PAR=PAR, chl=chl, mld=mld, sst=sst,
             sigma=sigma, rho=rho, z_m=z_m, yellow_substance=yellow_substance,
             alpha_b=alpha_b, pbm=pbm, zno3=zno3)
    s.update(case1_iops(chl, yellow_substance) if iops is None else iops)
    return s


def case1_iops(chl, yellow_substance=0.3):
    """GIOP-style inputs derived from Chl with the PSM case-1 relationships, so the two optics
    modules see the same water. aph443 follows the CAFE/Bricaud normalisation."""
    aph443 = 0.03711 * chl ** 0.61479
    adg443 = yellow_substance * aph443 * np.exp(-0.014 * 3)
    power = -np.log10(chl)
    bbtilda = np.clip((0.78 + 0.42 * power) * 0.01, 0.0005, 0.01)
    bbp443 = 0.407 * chl ** 0.795 * (660 / 443) ** power * bbtilda
    return dict(aph_443=aph443, adg_443=adg443, bbp_443=bbp443, bbp_s=max(power, 0.0))


def daylength_days(s):
    return daylight.daylength_hours(s["date"], s["lat"]) / 24.0


def time_grid(s, nt):
    """Mid-points of nt equal intervals between sunrise and sunset (daylight.time_midpoints),
    the fraction of daylight at each, and the interval length in hours."""
    times, dt_h = daylight.time_midpoints(s["date"], s["lat"], nt)
    return times, (np.arange(nt) + 0.5) / nt, dt_h


def wl_weights(wl, rule="trapz"):
    if rule == "psm":   # light_field.ipynb convention: d_lambda including the last band
        return np.append(np.diff(wl), np.diff(wl)[-1]).astype(float)
    w = np.zeros(wl.size)
    d = np.diff(wl)
    w[:-1] += d / 2
    w[1:] += d / 2
    return w


def psm_to_cafe(alpha_b, pbm, abar_star):
    """alpha^B [mgC mgChl-1 h-1 (umol m-2 s-1)-1], P^B_m, abar* [m2 mgChl-1] -> phi, Ek."""
    return dict(phi=alpha_b / (MGC_H_PER_UMOLC_S * abar_star), Ek=pbm / alpha_b)


def cafe_to_psm(phi, Ek, abar_star):
    alpha_b = MGC_H_PER_UMOLC_S * phi * abar_star
    return dict(alpha_b=alpha_b, pbm=alpha_b * Ek)


# --------------------------------------------------------------------------------------
# Optics modules: return aphi(z,l), a(z,l), bb(z,l), chl(z)
# --------------------------------------------------------------------------------------
def optics_psm(s, wl, depths):
    chlz = chlorophyll.sinusodal_profile(s["chl"], sigma=s["sigma"], rho=s["rho"], z_m=s["z_m"],
                                         depths=depths)
    aphi, _ = absorption.calc_ac(chlz, wavelengths=wl)
    aw, ay, bbr, bw = (scatter.calc_aw(wl), scatter.calc_ay(wl), scatter.calc_bbr(wl),
                       scatter.calc_bw(wl))
    ay440 = s["yellow_substance"] * aphi[:, np.argmin(np.abs(wl - 440))]
    a = aw + aphi + ay440[:, None] * ay + 2.0 * bbr
    power = -np.log10(chlz)
    bbtilda = np.clip((0.78 + 0.42 * power) * 0.01, 0.0005, 0.01)
    bc = np.maximum(0.407 * chlz[:, None] ** 0.795 * (660.0 / wl) ** power[:, None], 0)
    bb = bc * bbtilda[:, None] + bw * 0.5
    return dict(aphi=aphi, a=a, bb=bb, chl=chlz)


def optics_cafe(s, wl, depths, ek_umol=None, zeu=None):
    """Satellite IOPs, uniform in the mixed layer; below the MLD aphi follows Eq. 18 using the
    CAFE Ek(z). ek_umol/zeu are taken from cafe_photoacclimation if not given."""
    o = cafe.iops(s["aph_443"], s["adg_443"], s["bbp_443"], s["bbp_s"], s["chl"], s["sst"], wl)
    if ek_umol is None:
        ek_umol, zeu, _ = cafe_photoacclimation(s, dict(a=o["a"][None], bb=o["bb"][None]), wl, depths)
    fact = cafe.aphi_factor(ek_umol, depths, s["mld"], zeu)
    aphi = o["aphi"][None, :] * fact[:, None]
    a = o["aw"] + o["adg"] + aphi
    bb = np.broadcast_to(o["bb"], aphi.shape).copy()
    return dict(aphi=aphi, a=a, bb=bb, chl=s["chl"] * fact, aphi_fact=fact)


def optics_abpm(s, wl, depths):
    """AbPM (Wu et al. 2024): one aph spectrum (Lee et al. 1998 shape) at all depths."""
    aw = scatter.calc_aw(wl)
    aph = abpm.aph_spectrum(s["aph_443"], wl)
    adg = s["adg_443"] * np.exp(-0.015 * (wl - 443))
    bbw = cafe.betasw_ZHH2009(wl, 35.0, s["sst"]) / 2
    bb = bbw + s["bbp_443"] * (443 / wl) ** s["bbp_s"]
    n = depths.size
    return dict(aphi=np.tile(aph, (n, 1)), a=np.tile(aw + aph + adg, (n, 1)),
                bb=np.tile(bb, (n, 1)), chl=np.full(n, float(s["chl"])))


def cafe_photoacclimation(s, optics, wl, depths):
    """CAFE Ek(z) [umol m-2 s-1] and Zeu from the surface optics of whichever module is active:
    Kd(490) from Lee et al. (2005) at noon zenith, Kd(PAR) from Morel et al. (2007)."""
    yd = s["date"].day_of_year
    solzen = cafe.noon_zenith_deg(s["lat"], yd)
    kd = cafe.kd_lee2005(optics["a"][0], optics["bb"][0], solzen)
    kdpar = cafe.kdpar_morel2007(np.interp(490, wl, kd))
    zeu = -np.log(0.1 / (s["PAR"] * 0.95)) / kdpar
    ek = cafe.ek_profile(s["PAR"], daylength_days(s), kdpar, s["mld"], zeu, depths)
    return ek, zeu, kdpar


# --------------------------------------------------------------------------------------
# Light modules: return scalar irradiance E0(t,z,l) [umol m-2 s-1 nm-1]
# --------------------------------------------------------------------------------------
def _propagate(I0, K, depths):
    """Ed(z) = I0 * prod_{layers above z} exp(-K dz), as in light_profile.compute_profile,
    but for any a(z,l), bb(z,l) (compute_profile derives the optics from Chl itself)."""
    dz = np.diff(depths)
    tau = np.vstack([np.zeros(K.shape[1]), np.cumsum(K[:-1] * dz[:, None], axis=0)])
    return I0 * np.exp(-tau)


def light_psm(s, optics, wl, depths, nt):
    times, frac, dt_h = time_grid(s, nt)
    E0 = np.empty((nt, depths.size, wl.size))
    for k, t in enumerate(times):
        irs = surface_light.instant(t, s["lat"], s["PAR"], wavelengths=wl)
        zen = np.rad2deg(daylight.zenith(t, s["lat"]))
        zenw = np.arcsin(np.sin(np.deg2rad(zen)) / 1.333)
        I0 = irs["direct"] + irs["diffuse"]
        mu_d = (irs["direct"] * np.cos(zenw) + irs["diffuse"] * 0.831) / I0
        E0[k] = _propagate(I0, (optics["a"] + optics["bb"]) / mu_d, depths) / mu_d
    return E0 * EINST_H_TO_UMOL_S, frac, dt_h


def light_cafe(s, optics, wl, depths, nt):
    _, frac, dt_h = time_grid(s, nt)
    DLh = daylight.daylength_hours(s["date"], s["lat"])
    ps = np.interp(wl, cafe.WAVELENGTHS, cafe.PAR_SPECTRUM)
    ps = ps / np.sum(ps * wl_weights(wl))
    solzen = cafe.noon_zenith_deg(s["lat"], s["date"].day_of_year)
    kd = cafe.kd_lee2005(optics["a"], optics["bb"], solzen)
    # Eu: absorbed light of a homogeneous column with the surface optics equals Q_PAR (Eq. 11)
    w = wl_weights(wl)
    a0, aphi0, kd0 = optics["a"][0], optics["aphi"][0], kd[0]
    Eu = np.sum(w * ps * aphi0 / a0) / np.sum(w * ps * aphi0 / kd0)
    Ed_shape = _propagate(ps, kd, depths)                     # per unit surface irradiance
    E_surf = np.pi / 2 * s["PAR"] * 0.95 / DLh * np.sin(np.pi * frac) * EINST_H_TO_UMOL_S
    return E_surf[:, None, None] * Ed_shape[None] * Eu, frac, dt_h


def light_abpm(s, optics, wl, depths, nt):
    """Downwelling irradiance with AbPM conventions; distributed over the day as a sinusoid
    (AbPM itself is daily, and its physiology only uses daily totals)."""
    _, frac, dt_h = time_grid(s, nt)
    DLh = daylight.daylength_hours(s["date"], s["lat"])
    ps = abpm.surface_spectrum(wl)
    ps = ps / np.sum(ps * wl_weights(wl))
    zen = abpm.mean_daylight_zenith_deg(s["lat"], s["date"].day_of_year)
    kd = cafe.kd_lee2005(optics["a"], optics["bb"], zen)
    Ed_shape = _propagate(ps, kd, depths)
    E_surf = np.pi / 2 * s["PAR"] / DLh * np.sin(np.pi * frac) * EINST_H_TO_UMOL_S
    return E_surf[:, None, None] * Ed_shape[None], frac, dt_h


def kd490_surface(s, optics, wl):
    """Kd(490) from the surface IOPs of the active optics: Lee et al. (2005) at the mean
    daylight zenith (WRM's light and physiology need only Kd(490))."""
    zen = abpm.mean_daylight_zenith_deg(s["lat"], s["date"].day_of_year)
    kd = cafe.kd_lee2005(optics["a"][0], optics["bb"][0], zen)
    return float(np.interp(490, wl, kd))


def light_wrm(s, optics, wl, depths, nt):
    """WRM conventions: Kd(l) from Kd(490) (Austin & Petzold 1986), constant with depth;
    scalar irradiance = Ed / 0.8; sinusoidal day; no surface loss."""
    _, frac, dt_h = time_grid(s, nt)
    DLh = daylight.daylength_hours(s["date"], s["lat"])
    ps = wrm.surface_spectrum(wl)
    ps = ps / np.sum(ps * wl_weights(wl))
    kd = wrm.kd_from_kd490(kd490_surface(s, optics, wl), wl)
    Ed_shape = ps * np.exp(-np.outer(depths, kd))
    E_surf = np.pi / 2 * s["PAR"] / DLh * np.sin(np.pi * frac) * EINST_H_TO_UMOL_S
    return E_surf[:, None, None] * Ed_shape[None] / wrm.MU, frac, dt_h


# --------------------------------------------------------------------------------------
# Physiology modules: return S(t,z) and Pmax(z) in mg C m-3 h-1
# --------------------------------------------------------------------------------------
def physiology_psm(s, optics, E0, w, alpha_units="umol"):
    aphi = optics["aphi"]
    abar = np.sum(aphi * w, axis=1) / np.sum(w)
    alpha = s["alpha_b"] * aphi / abar[:, None]                 # alpha^B(z,l)
    if alpha_units == "W":   # light_field.ipynb: alpha^B per (W m-2), irradiance in Einst h-1
        alpha = alpha / W_TO_EINST_H / EINST_H_TO_UMOL_S
    S = optics["chl"] * np.sum(alpha * E0 * w, axis=-1)
    Pmax = s["pbm"] * optics["chl"]
    return S, np.broadcast_to(Pmax, S.shape)


def physiology_cafe(s, optics, E0, w, ek_umol, spectral_factor=1.0, osu_daylength=False):
    aphi = optics["aphi"]
    abar = np.sum(aphi * w, axis=1) / np.sum(w)
    Q = np.sum(aphi * E0 * w, axis=-1)                          # umol photons m-3 s-1
    phimax = cafe.phimax_from_ek(ek_umol)
    ek_eff = ek_umol * spectral_factor / (daylength_days(s) if osu_daylength else 1.0)
    S = MGC_H_PER_UMOLC_S * phimax * Q
    Pmax = MGC_H_PER_UMOLC_S * phimax * abar * ek_eff
    return S, np.broadcast_to(Pmax, S.shape)


def physiology_wrm(s, optics, E0, w, wl, pmax_aph=None, phi_max=None):
    """WRMe: S = 43.2 phi_max int(aph E0) [mg C m-3 h-1]; Pmax = 12000 aph(440) P^aph_max.
    P^aph_max and phi_max come from Kd(490) (Eqs. 13-14) unless given."""
    kd490 = kd490_surface(s, optics, wl)
    P = wrm.pmax_aph440_est(kd490) if pmax_aph is None else pmax_aph
    phi = wrm.phi_max_est(P) if phi_max is None else phi_max
    aph = optics["aphi"]
    aph440 = np.array([np.interp(440, wl, row) for row in aph])
    Q = np.sum(aph * E0 * w, axis=-1)                                # umol photons m-3 s-1
    S = MGC_H_PER_UMOLC_S * max(phi, 0.0) * Q
    Pmax = 12000.0 * aph440 * P
    return S, np.broadcast_to(Pmax, S.shape), phi, P, kd490


def physiology_abpm(s, optics, E0, w, dt_h, phi_m=abpm.PHI_M, K_phi=abpm.K_PHI, nu=abpm.NU):
    """Production directly [mg C m-3 h-1]: phi from the daily PAR dose at each depth times the
    absorbed light. Returns P(t,z) (no S/Pmax split)."""
    Q = np.sum(optics["aphi"] * E0 * w, axis=-1)                      # umol photons m-3 s-1
    par_day = np.sum(E0 * w, axis=-1).sum(axis=0) * dt_h * 3600e-6    # mol photons m-2 d-1
    phi = abpm.quantum_yield(par_day, phi_m, K_phi, nu)
    return MGC_H_PER_UMOLC_S * phi * Q, phi, par_day


def nutrient_factor(s, depths, mode="cbpm"):
    """Nutrient (and temperature) stress factor f(z) in [0, 1] that multiplies production.

    'cbpm'       : CbPM2's f(nut,T) = ((Chl:C)_sat - y0)/((Chl:C)_max - y0) (Westberry et al.
                   2008): observed Chl:C (Chl / bbp-derived carbon) against the Chl:C that
                   photoacclimation to mixed-layer light alone would give. Constant with depth,
                   as in CbPM2, where it scales growth at every depth.
    'nitracline' : the same surface value, relaxing to 1 at and below the nitracline depth
                   s['zno3'] with CbPM2's 1/0.075 = 13 m length scale:
                   f(z) = f0 + (1 - f0) exp(-0.075 max(zno3 - z, 0)).
    """
    dlh = daylight.daylength_hours(s["date"], s["lat"])
    k490 = cbpm.kd490_from_chl(s["chl"])
    zno3 = s.get("zno3") or 0.0
    out = cbpm.cbpm2(s["chl"], s["bbp_443"], s["PAR"], k490, s["mld"], zno3, dlh, full_output=True)
    f0 = float(np.clip(out.get("nutTempFunc", 1.0), 0.0, 1.0))
    if mode == "cbpm":
        return np.full(depths.size, f0)
    if mode == "nitracline":
        if s.get("zno3") is None:
            raise ValueError("mode 'nitracline' needs the scenario's zno3")
        return f0 + (1 - f0) * np.exp(-0.075 * np.maximum(s["zno3"] - depths, 0.0))
    raise ValueError(mode)


SHAPES = {
    "exp": lambda x: -np.expm1(-x),
    "jassby": np.tanh,
    "cafe": lambda x: x * np.tanh(1.0 / np.maximum(x, 1e-12)),
}


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------
def run(s, optics="psm", light="psm", physiology="psm", shape=None, nt=24,
        wavelengths=None, depths=None, zmax=None, spectral_factor=1.0, osu_daylength=False,
        alpha_units="umol", wl_rule="trapz", nutrient=None, nutrient_models=("cafe", "abpm")):
    """Daily, depth-integrated production [mg C m-2 d-1] and diagnostics.

    zmax: None integrates the full depth grid; 'zeu' stops at the CAFE euphotic depth;
    'zeu1' at 1 % of surface daily PAR; a number stops at that depth.
    nutrient: None, 'cbpm' or 'nitracline' (see nutrient_factor). The factor multiplies
    production (efficiency and maximum rate alike) for the physiologies in nutrient_models.
    By default PSM is left out: its province P-I parameters already carry the nutrient regime.
    """
    wl = config.wavelengths if wavelengths is None else np.asarray(wavelengths, float)
    depths = config.depths if depths is None else np.asarray(depths, float)
    w = wl_weights(wl, wl_rule)

    if optics == "psm":
        opt = optics_psm(s, wl, depths)
        ek, zeu, kdpar = cafe_photoacclimation(s, opt, wl, depths)
    elif optics == "cafe":
        o0 = cafe.iops(s["aph_443"], s["adg_443"], s["bbp_443"], s["bbp_s"], s["chl"], s["sst"], wl)
        ek, zeu, kdpar = cafe_photoacclimation(s, dict(a=o0["a"][None], bb=o0["bb"][None]), wl, depths)
        opt = optics_cafe(s, wl, depths, ek, zeu)
    elif optics == "abpm":
        opt = optics_abpm(s, wl, depths)
        ek, zeu, kdpar = cafe_photoacclimation(s, opt, wl, depths)
    else:
        raise ValueError(optics)

    if light == "psm":
        E0, frac, dt_h = light_psm(s, opt, wl, depths, nt)
    elif light == "cafe":
        E0, frac, dt_h = light_cafe(s, opt, wl, depths, nt)
    elif light == "abpm":
        E0, frac, dt_h = light_abpm(s, opt, wl, depths, nt)
    elif light == "wrm":
        E0, frac, dt_h = light_wrm(s, opt, wl, depths, nt)
    else:
        raise ValueError(light)

    if physiology == "psm":
        S, Pmax = physiology_psm(s, opt, E0, w, alpha_units)
        shape = shape or "exp"
    elif physiology == "cafe":
        S, Pmax = physiology_cafe(s, opt, E0, w, ek, spectral_factor, osu_daylength)
        shape = shape or "cafe"
    elif physiology == "abpm":
        P_tz, phi_abpm, par_day = physiology_abpm(s, opt, E0, w, dt_h)
        S, Pmax, shape = P_tz, np.full(depths.size, np.nan), "daily"
    elif physiology == "wrm":
        S, Pmax, phi_wrm, pmax_aph_wrm, kd490_wrm = physiology_wrm(s, opt, E0, w, wl)
        shape = shape or "exp"
    else:
        raise ValueError(physiology)

    if physiology != "abpm":
        P_tz = Pmax * SHAPES[shape](S / Pmax)                  # mg C m-3 h-1
    f_nut = np.ones(depths.size)
    if nutrient is not None and physiology in nutrient_models:
        f_nut = nutrient_factor(s, depths, nutrient)
        P_tz = P_tz * f_nut
    P_z = P_tz.sum(axis=0) * dt_h                              # mg C m-3 d-1 (midpoint rule)
    E_par = np.sum(E0 * w, axis=-1)
    if zmax == "zeu":
        zmax = zeu
    elif zmax == "zeu490":     # WRM, Eq. 12: -ln(0.01)/Kd(490)
        zmax = wrm.euphotic_depth(kd490_surface(s, opt, wl))
    elif zmax == "zeu1":       # 1 % of surface daily PAR (AbPM, PSM convention)
        pd_ = E_par.sum(axis=0)
        zmax = float(np.interp(-np.log(0.01), -np.log(pd_ / pd_[0]), depths))
    zmax = depths[-1] if zmax is None else min(float(zmax), depths[-1])
    mask = depths <= zmax
    zz = np.append(depths[mask], zmax)
    PP = np.trapezoid(np.append(P_z[mask], np.interp(zmax, depths, P_z)), zz)
    return dict(PP=PP, P_z=P_z, P_tz=P_tz, S=S, Pmax=Pmax, E_par=E_par, E0=E0, frac=frac,
                dt_h=dt_h, optics=opt, ek_umol=ek, zeu=zeu, kdpar=kdpar, depths=depths, f_nut=f_nut,
                wavelengths=wl, shape=shape, settings=dict(optics=optics, light=light,
                physiology=physiology, shape=shape))


def factorial(s, models=("psm", "cafe"), optics_models=None, light_models=None,
              physiology_models=None, **kw):
    """Run every combination of optics x light x physiology (native P-I shapes). `models` sets
    all three lists unless a component's own list is given (WRM has no optics option of its
    own: its constant-aph assumption is AbPM's)."""
    rows = []
    for o in (optics_models or [m for m in models if m != "wrm"]):
        for l in (light_models or models):
            for p in (physiology_models or models):
                r = run(s, optics=o, light=l, physiology=p, **kw)
                rows.append(dict(optics=o, light=l, physiology=p, PP=r["PP"]))
    return pd.DataFrame(rows)
