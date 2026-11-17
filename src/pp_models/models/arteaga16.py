"""Arteaga et al. (2016) optimality-based growth and Chl:C model.

Optimality-based phytoplankton growth and Chl:C model of Arteaga, Pahlow & Oschlies
(2014, GBC 28, 648-661; 2016, GBC 30, 1791-1810), built on the chain model of Pahlow,
Dietze & Oschlies (2013, MEPS 489, 1-16). Mixed-layer model: nitrate, light and
temperature set the optimal N:C quota, chloroplast Chl:C and growth rate; satellite Chl
divided by the modelled Chl:C gives phytoplankton carbon.

Light (Arteaga 2014 Eq. 1, 2016 Eq. 1):
    Ig  = PAR exp(-K490 MLD / 2) / D        D = day length as a fraction of 24 h
Temperature (2014 Appendix, 2016 Eq. 8):
    V0 = V0C = V0N = 1.4 x 1.066^T                   mol mol C-1 d-1
Chloroplast (Pahlow et al. 2013, Eqs. 2, A1-A5):
    S_I    = 1 - exp(-alpha Ig theta / V0)
    A(theta) = D V0 S_I (1 - zeta_chl theta) - zeta_chl theta R_M
               daily C gain per unit chloroplast C
    theta_opt maximises A; theta_opt = 0 below I0 = zeta_chl R_M / (D alpha)    (Eq. A5)
Nutrient uptake (optimal uptake kinetics, Smith & Yamanaka 2007; Pahlow et al. 2013,
Eq. 7):
    V*_N = (1/sqrt(V0) + 1/sqrt(A0 N))^-2
           phosphate replete, so all uptake capacity goes to N (f_N = 1), as
           Arteaga et al. 2016 assume
Balanced growth (Pahlow et al. 2013 Eqs. 1-4, A2):
    mu = (1 - Q_s/Q - f_V) A - zeta_N f_V V*_N,   with  mu Q = f_V V*_N
    =>  mu(Q) = A (1 - Q_s/Q) / (1 + zeta_N Q + A Q / V*_N)
    optimal Q = Q_s [1 + sqrt(1 + 1/(Q_s k))],  k = zeta_N + A / V*_N    (maximises mu)
    f_V = mu Q / V*_N
Cell Chl:C (2016 Eq. 7):  Chl:C = theta_opt (1 - Q_s/Q - f_V)        g Chl (mol C)-1
Spatially varying affinities (2016 Eqs. 11-12), solved by fixed-point iteration:
    alpha = 1.0 L_I + 0.3,   A0 = 100 L_N + 40,   L_I = 1 - S_I,  L_N = Q_s / Q

Parameters (2016 Table 1): Q_s = 0.025 mol N mol C-1, zeta_chl = 0.6 mol C (g Chl)-1,
zeta_N = 0.6 mol C (mol N)-1; R_M (Chl maintenance cost) = 0.1 d-1 (2014 Table 1; not
listed in 2016).

What is reconstructed rather than read: the 2014/2016 papers give V*_N, R_chl and the
f_V optimisation only by reference to Pahlow et al. (2013). The chloroplast cost (A1),
daily gain (A2) and the uptake kinetics were read from that paper's equations; the
closed-form optimal Q follows from maximising mu(Q) above and matches the form of Pahlow
& Oschlies (2013). The subsistence quota in L_N is taken equal to Q_s. Chl:C is solved
numerically (bounded scalar maximisation of A) instead of through the Lambert-W
expression, to avoid transcription errors.

Arteaga et al. (2016) report Chl:C and phytoplankton carbon, not NPP. NPP here is mu x C
for the mixed layer (mg C m-3 d-1) and, for a column value comparable with the other
modules, C mu Zeu h(PAR) as in CbPM (Behrenfeld et al. 2005, Eq. 5). That column step is
borrowed, not part of the 2016 paper.
Units: PAR mol photons (E) m-2 d-1, nitrate umol L-1, Chl mg m-3. Carbon in mg C m-3.
"""
import numpy as np
from scipy.optimize import minimize_scalar

from ..astronomy.solar import daylength_hours

Q_S = 0.025
ZETA_CHL = 0.6
ZETA_N = 0.6
R_M = 0.1


def v0(T):
    """Maximum nutrient-uptake rate, ``1.4 * 1.066^T``.

    Parameters
    ----------
    T : float or array_like
        Temperature [degrees C].

    Returns
    -------
    float or ndarray
        V0 [d-1].
    """
    return 1.4 * 1.066 ** np.asarray(T, float)


def chloroplast(Ig, D, V0, alpha, zeta_chl=ZETA_CHL, r_m=R_M):
    """Optimal chloroplast allocation for a given light.

    Parameters
    ----------
    Ig : float
        Light [mol photons m-2 d-1, daylight mean scaled to the day].
    D : float
        Day length as a fraction of a day.
    V0 : float
        Maximum rate [d-1].
    alpha : float
        Chl-specific light affinity.
    zeta_chl : float, optional
        Cost of Chl synthesis. Default 0.6.
    r_m : float, optional
        Maintenance respiration [d-1]. Default 0.1.

    Returns
    -------
    theta : float
        Optimal chloroplast Chl:C [g Chl (mol C)-1]; 0 below the compensation light.
    S_I : float
        Light saturation, ``1 - exp(-alpha Ig theta / V0)``.
    A : float
        Daily net gain of the chloroplast [d-1].
    """
    if Ig <= zeta_chl * r_m / (D * alpha):
        return 0.0, 0.0, -0.0
    def negA(th):
        """Negative daily gain as a function of the chloroplast Chl:C.

        Parameters
        ----------
        th : float
            Chloroplast Chl:C [g Chl (mol C)-1].

        Returns
        -------
        float
            ``-A(theta)`` [d-1], minimised by `chloroplast`.
        """
        si = 1 - np.exp(-alpha * Ig * th / V0)
        return -(D * V0 * si * (1 - zeta_chl * th) - zeta_chl * th * r_m)
    res = minimize_scalar(negA, bounds=(0.0, 1.0 / zeta_chl), method="bounded",
                          options={"xatol": 1e-9})
    th = float(res.x)
    si = 1 - np.exp(-alpha * Ig * th / V0)
    return th, float(si), float(-res.fun)


def uptake(V0, A0, N):
    """Nutrient-uptake rate (Pahlow 2005 optimal uptake).

    Parameters
    ----------
    V0 : float
        Maximum rate [d-1].
    A0 : float
        Nutrient affinity.
    N : float
        Nitrate [umol L-1].

    Returns
    -------
    float
        Uptake rate [d-1]; 0 when nitrate is 0.
    """
    if N <= 0:
        return 0.0
    return (1 / np.sqrt(V0) + 1 / np.sqrt(A0 * N)) ** -2


def growth(Ig, D, T, nitrate_um, alpha=None, A0=None, n_iter=30):
    """Optimal growth rate and allocation (Pahlow et al. 2013, Arteaga et al. 2016).

    Parameters
    ----------
    Ig : float
        Light [mol photons m-2 d-1, daylight mean scaled to the day].
    D : float
        Day length as a fraction of a day.
    T : float
        Temperature [degrees C].
    nitrate_um : float
        Nitrate [umol L-1].
    alpha : float, optional
        Light affinity. Default: from the fixed point with `A0`.
    A0 : float, optional
        Nutrient affinity. Default: from the fixed point with `alpha`.
    n_iter : int, optional
        Fixed-point iterations for `alpha` and `A0`. Default 30.

    Returns
    -------
    dict
        ``mu`` growth rate [d-1], cell quota ``Q``, uptake allocation ``fV``,
        chloroplast ``theta``, ``S_I``, ``A``, ``chl_c`` [g Chl (g C)-1],
        ``chl_c_g_per_molC``, and the ``alpha``, ``A0`` and ``V0`` used.
    """
    V0 = float(v0(T))
    N = nitrate_um / 1000.0                                   # mol m-3
    dyn = alpha is None or A0 is None
    a_, A0_ = (0.8 if alpha is None else alpha), (100.0 if A0 is None else A0)
    for _ in range(n_iter if dyn else 1):
        th, si, A = chloroplast(Ig, D, V0, a_)
        vn = uptake(V0, A0_, N)
        if A <= 0 or vn <= 0:
            Q, mu, fv = Q_S, 0.0, 0.0
        else:
            k = ZETA_N + A / vn
            Q = Q_S * (1 + np.sqrt(1 + 1 / (Q_S * k)))
            mu = A * (1 - Q_S / Q) / (1 + ZETA_N * Q + A * Q / vn)
            fv = mu * Q / vn
        if dyn:
            a_new = 1.0 * (1 - si) + 0.3 if alpha is None else a_
            A0_new = 100.0 * (Q_S / Q) + 40.0 if A0 is None else A0_
            if abs(a_new - a_) < 1e-9 and abs(A0_new - A0_) < 1e-9:
                break
            a_, A0_ = a_new, A0_new
    chl_c = th * (1 - Q_S / Q - fv)                             # g Chl mol C-1
    return dict(mu=float(mu), Q=float(Q), fV=float(fv), theta=th, S_I=si, A=A,
                chl_c_g_per_molC=chl_c, chl_c=chl_c / 12.0, alpha=a_, A0=A0_, V0=V0)


def arteaga16(PAR, chl, sst, nitrate, mld, k490, lat, yd, alpha=None, A0=None,
              full_output=False):
    """Column NPP from optimal growth times carbon (Arteaga et al. 2016).

    Growth from `growth` in the mixed-layer light, times carbon from Chl and the
    optimal Chl:C, scaled over the euphotic depth as in the CbPM.

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    chl : float
        Surface Chl [mg m-3].
    sst : float
        Sea surface temperature [degrees C].
    nitrate : float
        Nitrate [umol L-1].
    mld : float
        Mixed-layer depth [m].
    k490 : float
        Kd(490) [m-1].
    lat : float
        Latitude [degrees north].
    yd : float
        Day of the year.
    alpha, A0 : float, optional
        Light and nutrient affinities (see `growth`).
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily column NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP`` and
        the `growth` fields, carbon ``C``, ``Ig``, ``D``, ``h``, ``npp_ml`` and ``zeu``.
    """
    DLh = daylength_hours(lat, yd)
    if PAR <= 0 or DLh <= 0:
        return dict(NPP=0.0) if full_output else 0.0
    D = DLh / 24.0
    Ig = PAR * np.exp(-k490 * mld / 2) / D
    g = growth(Ig, D, sst, nitrate, alpha, A0)
    C = chl / g["chl_c"] if g["chl_c"] > 0 else np.nan        # mg C m-3 (chl_c in g/g)
    # mg C m-3 d-1 (no growth below I0)
    npp_ml = g["mu"] * C if g["chl_c"] > 0 else 0.0
    zeu = -np.log(0.01) / k490
    h = 0.66125 * PAR / (PAR + 4.1)
    NPP = npp_ml * zeu * h
    if not full_output:
        return float(NPP)
    g.update(NPP=float(NPP), npp_ml=float(npp_ml), C=float(C), Ig=Ig, D=D, zeu=zeu, h=h)
    return g
