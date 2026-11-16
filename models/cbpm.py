"""
CbPM2: spectrally and depth-resolved Carbon-based Productivity Model
(Westberry, Behrenfeld, Siegel & Boss 2008, GBC 22, GB2024, doi:10.1029/2007GB003078).

Python port of the OSU reference code `opp_cbpm2.c`
(https://orca.science.oregonstate.edu/cbpm2.code.php, revision 01-25-2023, 300 m depth).
With default arguments it reproduces the C code to round-off.

    NPP = integral over z of mu(z) * C(z)            [mg C m-2 d-1]
    C   = 13000 * (bbp - 0.00035)                    phytoplankton carbon [mg C m-3]
    mu  = mu_max * f(nut,T) * f(Ig),  mu_max = 2 d-1
    f(nut,T) = ((Chl/C)_sat - y0) / ((Chl/C)_max - y0),  y0 = 0.0003
    f(Ig)    = 1 - exp(-5 Ig),  Ig = median mixed-layer light [mol photons m-2 h-1]
    (Chl/C)_max = 0.022 + (0.045 - 0.022) exp(-3 Ig)

Below the mixed layer Chl:C photoacclimates to the local light and is reduced above the
nitracline, carbon declines where growth falls below 0.1 d-1, and Kd(l) follows the
modelled Chl (Morel & Maritorena 2001) plus a constant non-algal offset.

Differences from the C code (all only where the C code misbehaves):
  * irr <= 0 returns 0 (as C); the C sentinel -9999 for a euphotic zone deeper than
    pure water is returned as NaN (`sentinel=True` restores -9999).
  * MLD <= 1 m: the C code reads index -1 at the first depth (undefined behaviour);
    here the first layer below the mixed layer starts from the surface values.
"""
import numpy as np

LAMBDA = np.array([400, 412, 443, 490, 510, 555, 625, 670, 700], dtype=float)
PAR_FRACTION = np.array([0.0029, 0.0032, 0.0035, 0.0037, 0.0037, 0.0036, 0.0032, 0.0030, 0.0024])
# Morel & Maritorena (2001): Kd = Kw + X * Chl**e
X = np.array([.11748, .122858, .107212, .07242, .05943, .03996, .04000, .05150, .03000])
E = np.array([.64358, .653270, .673358, .68955, .68567, .64204, .64700, .69500, .60000])
KW = np.array([.01042, .007932, .009480, .01660, .03385, .06053, .28400, .43946, .62438])

# Austin & Petzold (1986)
AP_WAVE = np.arange(350, 701, 10, dtype=float)
AP_M = np.array([2.1442, 2.0504, 1.9610, 1.8772, 1.8009, 1.7383, 1.7591, 1.6974, 1.6108, 1.5169,
                 1.4158, 1.3077, 1.1982, 1.0955, 1.0000, 0.9118, 0.8310, 0.7578, 0.6924, 0.6350,
                 0.5860, 0.5457, 0.5146, 0.4935, 0.4840, 0.4903, 0.5090, 0.5380, 0.6231, 0.7001,
                 0.7300, 0.7301, 0.7008, 0.6245, 0.4901, 0.2891])
AP_KDW = np.array([0.0510, 0.0405, 0.0331, 0.0278, 0.0242, 0.0217, 0.0200, 0.0189, 0.0182, 0.0178,
                   0.0176, 0.0176, 0.0179, 0.0193, 0.0224, 0.0280, 0.0369, 0.0498, 0.0526, 0.0577,
                   0.0640, 0.0723, 0.0842, 0.1065, 0.1578, 0.2409, 0.2892, 0.3124, 0.3296, 0.3290,
                   0.3559, 0.4105, 0.4278, 0.4521, 0.5116, 0.6514])

MU_MAX = 2.0          # d-1 (Banse 1991)
Y0 = 0.0003           # minimum Chl:C (mu = 0)
MU_CARBON = 0.1       # d-1; below this growth rate, carbon declines with depth
SURFACE_TRANSMISSION = 0.975
NZ = 300              # 1 m steps, z = 1 ... 300 m
PURE_WATER_ZEU_INDEX = 186


def austin_petzold_1986(lam, k490):
    """Kd(lambda) [m-1] from Kd(490) (Austin & Petzold 1986)."""
    M = np.interp(lam, AP_WAVE, AP_M)
    Kdw = np.interp(lam, AP_WAVE, AP_KDW)
    return M / AP_M[14] * (k490 - AP_KDW[14]) + Kdw


def _trapz_lambda(E):
    return np.sum(np.diff(LAMBDA) * (E[1:] + E[:-1]) / 2, axis=0)


def cbpm2(chl, bbp, irr, k490, mld, zno3, daylength, full_output=False, sentinel=False):
    """Daily NPP [mg C m-2 d-1].

    chl        surface Chl [mg m-3]
    bbp        particulate backscatter [m-1] (443 nm in the OSU products)
    irr        daily PAR [mol photons m-2 d-1]
    k490       Kd(490) [m-1]
    mld        mixed layer depth [m]
    zno3       nitracline depth [m]
    daylength  day length [h]
    """
    if irr <= 0.0:
        return dict(npp=0.0) if full_output else 0.0

    z = np.arange(1, NZ + 1, dtype=float)
    Klambda = austin_petzold_1986(LAMBDA, k490)
    Eo = irr * PAR_FRACTION
    par_mld = _trapz_lambda(Eo * SURFACE_TRANSMISSION * np.exp(-Klambda * mld / 2.0)) / daylength
    IgFunc = 1 - np.exp(-5.0 * par_mld)

    bbp = 0.00036 if bbp < 0.00035 else bbp
    carbon = 13000.0 * (bbp - 0.00035)
    chlC_sat = max(chl / carbon, Y0)
    chlC_max = 0.022 + (0.045 - 0.022) * np.exp(-3.0 * par_mld)
    delChlC = chlC_max - chlC_sat
    nutTempFunc = (chlC_sat - Y0) / (chlC_max - Y0)
    Kdif = Klambda - (KW + X * chl ** E)          # non-algal attenuation, kept with depth

    chl_C = np.empty(NZ); chlz = np.empty(NZ); mu = np.empty(NZ); Cz = np.empty(NZ)
    Ez = np.empty((9, NZ)); parz = np.empty(NZ)
    mu_ml = min(MU_MAX * nutTempFunc * IgFunc, MU_MAX)
    for m in range(NZ):
        if z[m] < mld:
            chl_C[m] = chlC_sat
            chlz[m] = chlC_sat * carbon
            mu[m] = mu_ml
            Ez[:, m] = Eo * SURFACE_TRANSMISSION * np.exp(-Klambda * z[m])
            Cz[m] = carbon
        else:
            if m == 0:   # MLD <= 1 m: start from the surface (C code reads index -1 here)
                chl_prev, E_prev, mu_prev = chl, Eo * SURFACE_TRANSMISSION, mu_ml
            else:
                chl_prev, E_prev, mu_prev = chlz[m - 1], Ez[:, m - 1], mu[m - 1]
            Kd = KW + X * chl_prev ** E + Kdif
            Ez[:, m] = E_prev * np.exp(-Kd * 1.0)
            par_h = _trapz_lambda(Ez[:, m]) / daylength
            deltaZ = max(zno3 - z[m], 0.0)
            chl_C[m] = 0.022 + (0.045 - 0.022) * np.exp(-3.0 * par_h) - delChlC * (1 - np.exp(-0.075 * deltaZ))
            mu[m] = min(MU_MAX * nutTempFunc * (1 - np.exp(-5.0 * par_h)), MU_MAX)
            Cz[m] = carbon if mu_prev >= MU_CARBON else carbon * mu_prev / MU_CARBON
            chlz[m] = chl_C[m] * Cz[m]
        parz[m] = _trapz_lambda(Ez[:, m])

    prcnt = parz / (irr * SURFACE_TRANSMISSION)
    above = np.nonzero(prcnt >= 0.01)[0]
    mzeu = above.max() if above.size else 0
    z_eu = np.nan
    if mzeu + 1 < NZ and prcnt[mzeu + 1] < 0.01:
        p0, p1 = prcnt[mzeu], prcnt[mzeu + 1]
        z_eu = z[mzeu] + (z[mzeu + 1] - z[mzeu]) * (p0 - 0.01) / (p0 - p1)
    ppz = mu * Cz                                  # mg C m-3 d-1
    if mzeu < PURE_WATER_ZEU_INDEX:
        npp = float(np.sum(np.diff(z) * (ppz[1:] + ppz[:-1]) / 2))
    else:
        npp = -9999.0 if sentinel else np.nan
    if not full_output:
        return npp
    return dict(npp=npp, z=z, ppz=ppz, mu=mu, carbon=Cz, chl=chlz, chl_C=chl_C, parz=parz,
                z_eu=z_eu, par_mld=par_mld, nutTempFunc=nutTempFunc, IgFunc=IgFunc,
                chlC_sat=chlC_sat, chlC_max=chlC_max, Klambda=Klambda)


def kd490_from_chl(chl):
    """Kd(490) from Chl with the Morel & Maritorena (2001) coefficients CbPM2 uses internally."""
    return KW[3] + X[3] * chl ** E[3]


if __name__ == "__main__":
    print(f"{cbpm2(chl=0.3, bbp=0.002, irr=40.0, k490=0.06, mld=30.0, zno3=80.0, daylength=13.0):.2f} mg C m-2 d-1")
