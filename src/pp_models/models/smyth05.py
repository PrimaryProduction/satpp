"""Smyth, Tilstone & Groom (2005): Morel (1991) with a radiative-transfer light field.

The PML wavelength-resolved model, as described by Smyth et al. (2005, JGR 110,
C10014). The Morel (1991) photosynthesis model is driven by a spectral light field
that includes CDOM (and, at single stations, SPM), and was reduced to a 364,500-entry
look-up table (PLUT) for satellite use. Neither the PLUT nor the code is public, so
this module rebuilds the model from the equations of the paper:

    P     = 12 int_0^L int_0^D int_400^700 Chl a*(l) E0(l,z,t) phi_mu(x) dl dz dt
                                                                            (Eq. 1)
    x     = PUR / KPUR(T),  KPUR(T) = 80 * 1.065^(T - 20) umol quanta m-2 s-1
                                                                         (Eqs. 2-3)
    phi_mu = phi_mu_max x^-1 (1 - exp(-x)) exp(-beta x),  phi_mu_max = 0.06,
             beta = 0.01                                                    (Eqs. 4-5)
    PAR(t) = pi PAR_day / (2 L) sin(pi t / L)                               (Eq. 6)
    Ed(l)  = PAR(t) times one Gregg & Carder (1990) spectrum, noon, day 181, 50 N,
             at 5 nm (the EdLUT)
    a      = aw (Pope & Fry 1997) + 0.06 Achl(l) Chl^0.65 + aCDOM(l)        (Eqs. 8-9)
    aCDOM  = aCDOM(440) exp(-0.014 (l - 440)) with
             aCDOM(440) = 0.8 [aw(440) + 0.06 Achl(440) Chl^0.65]  ("missing" CDOM,
             Eqs. 15-16), or 0.571 aCDOM(400) exp(-0.014 (l - 440)) when given (Eq. 14)
    b      = bw (Morel 1974) + 0.407 Chl^0.795 (660 / l)^log10(Chl)       (Eqs. 10-12)
    E0     = Ed / mu0 [1 + (0.425 mu0 - 0.19) b / a]^0.5,  mu0 = 0.86        (Eq. 18)
    D      = depth of 1 % PAR (Table 2)

Achl(l) is the normalised phytoplankton absorption of Prieur & Sathyendranath (1981,
Table 2). Chl, T and the physiology are uniform with depth, as in the satellite version.

Substitutions, because the paper does not specify them or because HYDROLIGHT is not
available here:

  * Kd(l). Smyth et al. took Kd(l, z) from HYDROLIGHT v3 runs (Petzold particle phase
    function, pure-water phase function for water, non-scattering CDOM) at noon on day
    181 at 50 N. `light="rte"` (default) uses instead the Lee et al. (2005)
    IOP-to-Kd relation with the same IOPs and the same sun position (26.6 degrees),
    with backscatter ratios 0.5 for water and 0.0183 (Petzold) for particles, and
    takes Kd uniform with depth. `light="morel88"` uses the case-I formulation of the
    paper's Section 2.1.1, Kd = Kw + chi Chl^e with the Morel (1988) Table 2.
  * a*(l). The paper defines it as the Chl-specific absorption "pertinent to the
    actual spectral light field" and says only that the parameterisations follow
    Morel et al. (1996); later PML papers say a*max (and phi_mu_max) are functions of
    Chl, but no paper we could read gives the functions. `astar="fixed"` (default)
    uses the standard run of Morel (1991, Table 2), a*max = 0.033 m2 (mg Chl)-1, with
    the Prieur & Sathyendranath (1981) shape. `astar="chl"` uses the phytoplankton
    term of the paper's own Eq. (9), a*(l) = 0.06 Achl(l) Chl^-0.35, so that the
    photosynthesis and the optics see the same absorption; a*max then reaches
    0.15 m2 (mg Chl)-1 at Chl = 0.07 and saturated rates well above observed ones.
  * The surface spectrum is the clear-sky model of `pp_models.light.clear_sky`
    (Bird 1984 with the Gregg & Carder 1990 adaptation, as used by the PSM) at the
    zenith angle of noon on day 181 at 50 N, without a surface reflection loss.

References
----------
Smyth, T. J., Tilstone, G. H. & Groom, S. B. (2005). Integration of radiative transfer
into satellite models of ocean primary production. J. Geophys. Res. 110, C10014.
Morel, A. (1988). Optical modeling of the upper ocean in relation to its biogenous
matter content (case I waters). J. Geophys. Res. 93, 10749-10768.
Prieur, L. & Sathyendranath, S. (1981). An optical classification of coastal and
oceanic waters based on the specific spectral absorption curves of phytoplankton
pigments, dissolved organic matter, and other particulate materials. Limnol.
Oceanogr. 26, 671-689.

Units: PAR mol photons m-2 d-1, Chl mg m-3, T degrees C, aCDOM m-1. Returns NPP in
mg C m-2 d-1.
"""
import numpy as np

from ..astronomy.solar import daylength_hours, solar_zenith_deg
from ..light import clear_sky
from ..optics.attenuation import kd_lee2005
from ..optics.water import calc_aw, calc_bw

WAVELENGTHS = np.arange(400.0, 701.0, 5.0)
PHI_MU_MAX = 0.06       # mol C (mol quanta)-1
KPUR20 = 80.0           # umol quanta m-2 s-1
BETA = 0.01             # photoinhibition parameter
MU0 = 0.86              # average cosine for downwelling irradiance
CDOM_FACTOR = 0.8       # Eq. 16
BB_RATIO_P = 0.0183     # Petzold particle backscatter ratio

_WL5 = np.arange(400.0, 701.0, 5.0)
# Prieur & Sathyendranath (1981) Table 2, normalised phytoplankton absorption ac*'
ACHL = np.array([
    0.687, 0.781, 0.828, 0.883, 0.913, 0.939, 0.973, 1.001, 1.000, 0.971, 0.944, 0.928,
    0.917, 0.902, 0.870, 0.839, 0.798, 0.773, 0.750, 0.717, 0.668, 0.645, 0.618, 0.582,
    0.528, 0.504, 0.474, 0.444, 0.416, 0.384, 0.357, 0.321, 0.294, 0.273, 0.276, 0.268,
    0.291, 0.274, 0.282, 0.249, 0.236, 0.279, 0.252, 0.268, 0.276, 0.299, 0.317, 0.333,
    0.334, 0.326, 0.356, 0.389, 0.441, 0.534, 0.595, 0.544, 0.502, 0.420, 0.329, 0.262,
    0.215])
# Morel (1988) Table 2: Kw, chi and e
KW88 = np.array([
    0.0209, 0.0200, 0.0196, 0.0189, 0.0183, 0.0182, 0.0171, 0.0170, 0.0168, 0.0166,
    0.0168, 0.0170, 0.0173, 0.0174, 0.0175, 0.0184, 0.0194, 0.0203, 0.0217, 0.0240,
    0.0271, 0.0320, 0.0384, 0.0445, 0.0490, 0.0505, 0.0518, 0.0543, 0.0568, 0.0615,
    0.0640, 0.0683, 0.0717, 0.0762, 0.0807, 0.0940, 0.1070, 0.1280, 0.1570, 0.2000,
    0.2530, 0.2790, 0.2960, 0.3030, 0.3100, 0.3150, 0.3200, 0.3250, 0.3300, 0.3400,
    0.3500, 0.3700, 0.4050, 0.4180, 0.4300, 0.4400, 0.4500, 0.4700, 0.5000, 0.5500,
    0.6500])
CHI88 = np.array([
    0.1100, 0.1110, 0.1125, 0.1135, 0.1126, 0.1104, 0.1078, 0.1065, 0.1041, 0.0996,
    0.0971, 0.0939, 0.0896, 0.0859, 0.0823, 0.0788, 0.0746, 0.0726, 0.0690, 0.0660,
    0.0636, 0.0600, 0.0578, 0.0540, 0.0498, 0.0475, 0.0467, 0.0450, 0.0440, 0.0426,
    0.0410, 0.0400, 0.0390, 0.0375, 0.0360, 0.0340, 0.0330, 0.0328, 0.0325, 0.0330,
    0.0340, 0.0350, 0.0360, 0.0375, 0.0385, 0.0400, 0.0420, 0.0430, 0.0440, 0.0445,
    0.0450, 0.0460, 0.0475, 0.0490, 0.0515, 0.0520, 0.0505, 0.0440, 0.0390, 0.0340,
    0.0300])
E88 = np.array([
    0.668, 0.672, 0.680, 0.687, 0.693, 0.701, 0.707, 0.708, 0.707, 0.704, 0.701, 0.699,
    0.700, 0.703, 0.703, 0.703, 0.703, 0.704, 0.702, 0.700, 0.700, 0.695, 0.690, 0.685,
    0.680, 0.675, 0.670, 0.665, 0.660, 0.655, 0.650, 0.645, 0.640, 0.630, 0.623, 0.615,
    0.610, 0.614, 0.618, 0.622, 0.626, 0.630, 0.634, 0.638, 0.642, 0.647, 0.653, 0.658,
    0.663, 0.667, 0.672, 0.677, 0.682, 0.687, 0.695, 0.697, 0.693, 0.665, 0.640, 0.620,
    0.600])


def kpur(sst):
    """Saturation parameter KPUR (Eq. 3).

    Parameters
    ----------
    sst : float
        Temperature [degrees C].

    Returns
    -------
    float
        KPUR [umol quanta m-2 s-1].
    """
    return KPUR20 * 1.065 ** (sst - 20.0)


def phi_mu(x, phi_max=PHI_MU_MAX, beta=BETA):
    """Net growth yield as a function of x = PUR / KPUR (Eqs. 4-5).

    Parameters
    ----------
    x : array_like
        Dimensionless usable irradiance.
    phi_max : float, optional
        Maximum quantum yield [mol C (mol quanta)-1]. Default 0.06.
    beta : float, optional
        Photoinhibition parameter. Default 0.01.

    Returns
    -------
    ndarray
        phi_mu [mol C (mol quanta)-1]; phi_max at x = 0.
    """
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(x > 1e-8, (1.0 - np.exp(-x)) / x, 1.0 - x / 2)
    return phi_max * f * np.exp(-beta * x)


ASTAR_MAX = 0.033       # m2 (mg Chl)-1, Morel (1991) standard run


def iops(chl, wavelengths=WAVELENGTHS, acdom400=None, astar="fixed"):
    """Absorption and scattering of Eqs. (8)-(16).

    Parameters
    ----------
    chl : float
        Chl [mg m-3].
    wavelengths : array_like, optional
        Wavelengths [nm] within 400-700. Default 5 nm.
    acdom400 : float, optional
        CDOM absorption at 400 nm [m-1] (Eq. 14). Default: the "missing" entry,
        CDOM tied to Chl (Eqs. 15-16).
    astar : {'fixed', 'chl'}, optional
        Chl-specific absorption for photosynthesis: a*max = 0.033 with the Prieur &
        Sathyendranath shape (default), or 0.06 Achl(l) Chl^-0.35 (Eq. 9).

    Returns
    -------
    dict
        ``aw``, ``aph``, ``acdom``, ``a``, ``bw``, ``bp``, ``b`` and ``bb`` [m-1], and
        ``astar`` [m2 (mg Chl)-1].
    """
    wl = np.asarray(wavelengths, float)
    achl = np.interp(wl, _WL5, ACHL)
    aw = calc_aw(wl)
    aph = 0.06 * achl * chl ** 0.65
    if acdom400 is None:
        acdom440 = CDOM_FACTOR * (np.interp(440.0, wl, aw)
                                  + 0.06 * np.interp(440.0, _WL5, ACHL) * chl ** 0.65)
        acdom = acdom440 * np.exp(-0.014 * (wl - 440.0))
    else:
        acdom = 0.571 * acdom400 * np.exp(-0.014 * (wl - 440.0))
    bw = calc_bw(wl)
    bp = 0.407 * chl ** 0.795 * (660.0 / wl) ** np.log10(chl)
    if astar == "fixed":
        ast = ASTAR_MAX * achl / ACHL.max()
    elif astar == "chl":
        ast = 0.06 * achl * chl ** -0.35
    else:
        raise ValueError(f"astar must be 'fixed' or 'chl', not {astar!r}")
    return dict(aw=aw, aph=aph, acdom=acdom, a=aw + aph + acdom, bw=bw, bp=bp,
                b=bw + bp, bb=0.5 * bw + BB_RATIO_P * bp, astar=ast)


def kd(chl, wavelengths=WAVELENGTHS, acdom400=None, light="rte"):
    """Spectral Kd of the model.

    Parameters
    ----------
    chl : float
        Chl [mg m-3].
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 5 nm.
    acdom400 : float, optional
        CDOM absorption at 400 nm [m-1]; see `iops`.
    light : {'rte', 'morel88'}, optional
        Lee et al. (2005) from the IOPs at the PLUT sun position (default), or
        Kw + chi Chl^e of Morel (1988).

    Returns
    -------
    ndarray
        Kd [m-1].
    """
    wl = np.asarray(wavelengths, float)
    if light == "morel88":
        return (np.interp(wl, _WL5, KW88)
                + np.interp(wl, _WL5, CHI88) * chl ** np.interp(wl, _WL5, E88))
    if light != "rte":
        raise ValueError(f"light must be 'rte' or 'morel88', not {light!r}")
    iop = iops(chl, wl, acdom400)
    return kd_lee2005(iop["a"], iop["bb"], float(solar_zenith_deg(50.0, 181, 12.0)))


def ed_shape(wavelengths=WAVELENGTHS):
    """Return the EdLUT, the surface quanta spectrum at noon on day 181 at 50 N.

    Parameters
    ----------
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 5 nm.

    Returns
    -------
    ndarray
        Spectral weights [nm-1] with ``trapezoid(w, wavelengths) = 1``.
    """
    wl = np.asarray(wavelengths, float)
    ir = clear_sky.all(float(solar_zenith_deg(50.0, 181, 12.0)), wl)
    q = (np.asarray(ir["direct"]) + np.asarray(ir["diffuse"])).ravel() * wl
    return q / np.trapezoid(q, wl)


def smyth05(PAR, chl, lat, yd, sst, acdom400=None, light="rte", astar="fixed",
            phi_max=PHI_MU_MAX,
            beta=BETA, dz=1.0, nt=48, zmax=300.0, wavelengths=WAVELENGTHS,
            full_output=False):
    """Daily NPP of the Smyth et al. (2005) model.

    Parameters
    ----------
    PAR : float
        Daily PAR just above the surface [mol photons m-2 d-1].
    chl : float
        Surface Chl, uniform with depth [mg m-3].
    lat : float
        Latitude [degrees north], for the day length.
    yd : float
        Day of the year.
    sst : float
        Temperature [degrees C].
    acdom400 : float, optional
        CDOM absorption at 400 nm [m-1]. Default: the "missing" entry (Eqs. 15-16).
    light : {'rte', 'morel88'}, optional
        Kd model; see `kd`.
    astar : {'fixed', 'chl'}, optional
        Chl-specific absorption for photosynthesis; see `iops`.
    phi_max : float, optional
        Maximum quantum yield [mol C (mol quanta)-1]. Default 0.06.
    beta : float, optional
        Photoinhibition parameter. Default 0.01.
    dz : float, optional
        Depth step [m]. Default 1 (Table 2).
    nt : int, optional
        Time steps over the day. Default 48.
    zmax : float, optional
        Deepest depth [m]. Default 300 (Table 2).
    wavelengths : array_like, optional
        Wavelengths [nm]. Default 400-700 nm at 5 nm.
    full_output : bool, optional
        Return a dict of intermediate fields instead of the column total.

    Returns
    -------
    float or dict
        Daily NPP [mg C m-2 d-1]. With `full_output`, a dict with ``NPP``, ``z``,
        ``pp_z`` [mg C m-3 d-1], ``PAR_z`` (noon, umol m-2 s-1), ``zeu``, ``kd``,
        ``astar``, ``KPUR``, ``DL`` and the IOPs.
    """
    L = daylength_hours(lat, yd)
    if PAR <= 0 or L <= 0:
        return dict(NPP=0.0) if full_output else 0.0
    wl = np.asarray(wavelengths, float)
    iop = iops(chl, wl, acdom400, astar)
    k = kd(chl, wl, acdom400, light)
    ratio = (1 + (0.425 * MU0 - 0.19) * iop["b"] / iop["a"]) ** 0.5 / MU0   # Eq. 18
    astar = iop["astar"]
    amax = astar.max()
    K = kpur(sst)
    shape = ed_shape(wl)

    z = np.arange(0.0, zmax + dz / 2, dz)
    att = np.exp(-np.outer(z, k))                                         # (z, l)
    # depth of 1 % PAR (the shape is the same at every time step)
    par_rel = np.trapezoid(shape * att, wl, axis=1)
    zeu = float(np.interp(-np.log(0.01), -np.log(par_rel), z))
    keep = z <= zeu
    z, att = z[keep], att[keep]

    Ls = L * 3600.0
    t = (np.arange(nt) + 0.5) / nt * Ls
    par_t = np.pi * PAR * 1e6 / (2 * Ls) * np.sin(np.pi * t / Ls)   # umol m-2 s-1
    E0 = par_t[:, None, None] * shape * att * ratio                 # (t, z, l)
    absorbed = np.trapezoid(E0 * astar, wl, axis=2)                 # umol mg-1 s-1
    x = absorbed / amax / K                                               # PUR / KPUR
    P = 12.0 * chl * absorbed * phi_mu(x, phi_max, beta)                  # ug C m-3 s-1
    pp_z = P.sum(axis=0) * (Ls / nt) / 1000.0                             # mg C m-3 d-1
    npp = float(np.trapezoid(pp_z, z))
    if not full_output:
        return npp
    noon = np.pi * PAR * 1e6 / (2 * Ls)
    return dict(iop, NPP=npp, z=z, pp_z=pp_z, PAR_z=noon * par_rel[keep], zeu=zeu,
                kd=k, amax=amax, KPUR=K, DL=L, wl=wl)
